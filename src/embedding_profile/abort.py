"""Aborting a migration in phase 'reembed' (spec D10.6, Revision 14).

Lock-first like acquire: the profile's `writer_seq` is bumped before the state is read, so an abort
never decides on a state a concurrent acquire is about to change. A refusal raises inside the
transaction, which rolls the bump back.
"""

from graphiti_core.driver.driver import GraphDriver

from src.embedding_profile import guard
from src.embedding_profile.leases import NothingToAbort, busy_refusal, swap_in_progress
from src.embedding_profile.profile import (
    EmbedderIdentity,
    GroupStatus,
    get_group_status,
)

_LOCK_AND_READ = """
MATCH (p:EmbeddingProfile {group_id: $g})
SET p.writer_seq = coalesce(p.writer_seq, 0) + 1
RETURN p.status AS status, p.phase AS phase, p.owner_id AS owner,
       p.target_model AS target_model, p.target_dimension AS target_dimension,
       p.prior_model AS prior_model,
       coalesce(p.lease_until <= datetime(), true) AS lease_expired,
       duration.inSeconds(coalesce(p.lease_renewed_at, p.migration_started_at), datetime())
           .milliseconds / 1000.0 AS lease_age
"""

_DELETE_SHADOWS = "MATCH (s:EmbeddingShadow {group_id: $g}) DELETE s"

_RESTORE = """
MATCH (p:EmbeddingProfile {group_id: $g})
SET p.provider = p.prior_provider, p.model = p.prior_model,
    p.dimension = p.prior_dimension, p.status = 'active'
REMOVE p.migration_id, p.phase, p.owner_id, p.lease_until, p.lease_renewed_at,
       p.migration_started_at,
       p.target_provider, p.target_model, p.target_dimension,
       p.prior_provider, p.prior_model, p.prior_dimension, p.last_error, p.last_error_at
"""

_DELETE_PROFILE = "MATCH (p:EmbeddingProfile {group_id: $g}) DELETE p"


async def abort(
    driver: GraphDriver, group_id: str, configured: EmbedderIdentity
) -> GroupStatus:
    async with driver.transaction() as tx:
        locked = await tx.run(_LOCK_AND_READ, g=group_id)
        row = await locked.single()
        if row is None or row["status"] != "migrating":
            raise NothingToAbort(f"nothing to abort in group {group_id}")
        if not row["lease_expired"]:
            raise busy_refusal(group_id, row)
        if row["phase"] == "swap":
            raise swap_in_progress(group_id, row)
        await (await tx.run(_DELETE_SHADOWS, g=group_id)).consume()
        restore = _DELETE_PROFILE if row["prior_model"] is None else _RESTORE
        await (await tx.run(restore, g=group_id)).consume()
    guard.invalidate(group_id)
    return await get_group_status(driver, group_id, configured)
