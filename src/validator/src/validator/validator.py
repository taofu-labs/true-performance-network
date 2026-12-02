import asyncio
import time

import bittensor as bt
import requests
import numpy as np
from loguru import logger

from common import settings as common_settings
from common.chain import current_block as get_current_block, get_subtensor, get_wallet
from competition import king_repo
from competition.benchmark_client import king_card_overrides, king_description, model_card
from competition.king_repo import KingRepoAccessError
from validator.validator_health import HealthServerMixin
from validator.api import LeaderApiMixin
from validator import settings as validator_settings
from validator import store

KING_COPY_ATTEMPTS = 3


class Validator(HealthServerMixin, LeaderApiMixin):
    def __init__(
        self,
        coldkey: str | None = None,
        wallet_hotkey: str | None = None,
        wallet=None,
        subtensor=None,
        metagraph=None,
    ):
        super().__init__()

        self.mode = common_settings.VALIDATOR_MODE
        if self.mode not in ("leader", "follower"):
            raise ValueError(f"VALIDATOR_MODE must be 'leader' or 'follower', got {self.mode!r}")

        self.wallet = wallet or get_wallet(
            coldkey=coldkey,
            hotkey=wallet_hotkey,
            wallet_path=validator_settings.WALLET_PATH,
        )
        self.hotkey = self.wallet.hotkey.ss58_address
        self.available: bool = True

        self._last_heartbeat: float = time.time()

        self._db = store.init_db()
        self._coordinator = None

        if self.mode == "follower":
            from validator.leader_client import LeaderClient
            self._leader_client = LeaderClient(validator_settings.LEADER_VALIDATOR_URL)

        logger.info(
            f"Running Validator (mode={self.mode}). Bittensor: {common_settings.BITTENSOR}. "
            f"Network: {common_settings.NETWORK}. Netuid: {common_settings.NETUID}"
        )
        self.subtensor = subtensor
        self.metagraph = metagraph
        if common_settings.BITTENSOR:
            self.subtensor = subtensor or get_subtensor()
            self.metagraph = metagraph or self.subtensor.subnets.metagraph(common_settings.NETUID)

        if common_settings.BITTENSOR and self.metagraph is not None:
            try:
                self.metagraph.hotkeys.index(self.wallet.hotkey.ss58_address)
            except ValueError:
                logger.warning(
                    f"Hotkey {self.wallet.hotkey.ss58_address} not registered on subnet {common_settings.NETUID} "
                    f"(network: {common_settings.NETWORK})"
                )

    def _get_coordinator(self):
        if self._coordinator is None:
            from competition.benchmark_client import make_coordinator
            self._coordinator = make_coordinator()
        return self._coordinator

    def _started_specs(self, current_block: int):
        """Every version that has gone live. A closed one is still evaluated: what was
        submitted while it was live is decided, even if it now pays nothing."""
        from common.models.competition import CompetitionSpec
        specs = [CompetitionSpec.model_validate(s) for s in store.list_competitions(self._db)]
        return [s for s in specs if s.start_block <= current_block]

    async def _leader_loop(self):
        """Leader loop — evaluates queued submissions in submission order, crowning kings."""
        logger.info(f"🔄 Starting leader loop for {self.hotkey[:8]}")

        while True:
            try:
                current_block = await asyncio.to_thread(get_current_block, self.subtensor)
                self.metagraph = await asyncio.to_thread(self.subtensor.subnets.metagraph, common_settings.NETUID)
                for spec in self._started_specs(current_block):
                    if store.paused_at(self._db, spec.id, spec.version):
                        logger.info(f"{spec.id} v{spec.version}: paused — not evaluating")
                        continue
                    await self.evaluate_pending(spec, current_block)
                await self.publish_due_kings(current_block)
            except Exception as e:
                logger.exception(f"Leader loop error: {e}")
            finally:
                await asyncio.sleep(validator_settings.VALIDATOR_LOOP_INTERVAL)

    async def evaluate_pending(self, spec, current_block: int) -> None:
        """Evaluate this version's pending submissions oldest first, each against the
        king it faces at that point. Stops at a coordinator outage so order holds."""
        from common.models.submission import MinerSubmission
        from competition.scoring import Standing, dethrones, improvement, required_improvement
        from validator.scorer import evaluate_submission, record_runs

        coordinator = self._get_coordinator()
        for row in store.submissions_for_competition(self._db, spec.id, spec.version, status="pending"):
            submission = MinerSubmission.model_validate_json(row["submission_json"])
            ev = await asyncio.to_thread(evaluate_submission, submission, spec, coordinator)
            if ev.retry:
                logger.warning(f"{spec.id} v{spec.version}: submission {row['id']} retried next tick — {ev.reason}")
                return
            record_runs(self._db, row["id"], submission, ev.runs)
            if not ev.ok:
                logger.info(f"{spec.id}: submission {row['id']} rejected — {ev.reason}")
                store.set_submission_result(self._db, row["id"], "rejected", ev.reason,
                                            measured_memory_kb=ev.measured_memory_kb, verified_scores=ev.scores)
                continue

            challenger = Standing(ev.final_score, ev.measured_memory_kb, row["submitted_block"])
            kings = [Standing(k["final_score"], k["measured_memory_kb"], k["submitted_block"])
                     for k in store.kings_for_competition(self._db, spec.id, spec.version)[-2:]]
            king = kings[-1] if kings else None
            previous = kings[-2] if len(kings) == 2 else None
            if not dethrones(challenger, king, previous, spec):
                needed = required_improvement(king, previous, challenger.submitted_block, spec)
                reason = f"needed {needed:.2%} over the king, got {improvement(challenger, king, spec):.2%}"
                logger.info(f"{spec.id}: submission {row['id']} evaluated, king holds — {reason}")
                store.set_submission_result(self._db, row["id"], "evaluated", reason, ev.final_score,
                                            ev.measured_memory_kb, ev.scores)
                continue

            try:
                copy_repo = await self._copy_king(spec, row, submission, ev)
            except KingRepoAccessError as e:
                logger.info(f"{spec.id}: submission {row['id']} would be king but its model is unreadable — {e}")
                store.set_submission_result(self._db, row["id"], "rejected", str(e), ev.final_score,
                                            ev.measured_memory_kb, ev.scores)
                continue
            except Exception as e:
                # ponytail: attempt count is in memory, so a restart grants another KING_COPY_ATTEMPTS.
                failures = self.__dict__.setdefault("_copy_failures", {})
                failures[row["id"]] = failures.get(row["id"], 0) + 1
                if failures[row["id"]] < KING_COPY_ATTEMPTS:
                    logger.warning(f"{spec.id} v{spec.version}: copying king {row['id']} failed "
                                   f"({failures[row['id']]}/{KING_COPY_ATTEMPTS}), retry next tick — {e}")
                    return
                logger.warning(f"{spec.id} v{spec.version}: copying king {row['id']} failed "
                               f"{KING_COPY_ATTEMPTS} times, rejecting — {e}")
                store.set_submission_result(self._db, row["id"], "rejected",
                                            f"copying the model failed {KING_COPY_ATTEMPTS} times",
                                            ev.final_score, ev.measured_memory_kb, ev.scores)
                failures.pop(row["id"])
                continue
            store.set_submission_result(self._db, row["id"], "evaluated", None, ev.final_score,
                                        ev.measured_memory_kb, ev.scores)
            store.crown(self._db, row["id"], crowned_block=current_block, copy_repo=copy_repo,
                        publish_at_block=current_block + spec.king_private_blocks if copy_repo else None)
            logger.info(f"👑 {spec.id} v{spec.version}: submission {row['id']} from {row['hotkey'][:8]} "
                        f"is king (score={ev.final_score:.6f}, memory={ev.measured_memory_kb:,}KB)")

    async def _copy_king(self, spec, row, submission, ev) -> str | None:
        """Copy a would-be king into HF_KING_ORG, private. None when copies are off."""
        if not validator_settings.HF_KING_ORG:
            return None
        # Count earlier copies, not hotkeys: a seed king may have a payout hotkey but is never copied.
        winner = 1 + sum(1 for k in store.kings_for_competition(self._db, spec.id, spec.version) if k["copy_repo"])
        dest = king_repo.dest_repo(validator_settings.HF_KING_ORG, spec.id, spec.version, winner)
        card = await asyncio.to_thread(self._king_card, spec, submission, ev, dest)
        await asyncio.to_thread(
            king_repo.copy_king, submission.repository, submission.file, submission.huggingface_revision,
            submission.file_sha256, store.get_hf_token(self._db, row["id"]), dest, card,
            validator_settings.HF_KING_TOKEN,
        )
        return dest

    def _king_card(self, spec, submission, ev, dest) -> str:
        kl = next((r for r in ev.runs if r.ok and r.kl_p99 is not None), None)
        description = king_description(spec.id, spec.version, submission.repository, submission.huggingface_revision,
                                       submission.file, ev.measured_memory_kb,
                                       kl.kl_p99 if kl else None, kl.score if kl else None)
        try:
            return self._get_coordinator().model_card(
                [r.run_id for r in ev.runs if r.ok],
                king_card_overrides(dest, description, spec.model_repo),
            )
        except Exception as e:
            logger.warning(f"{spec.id} v{spec.version}: coordinator model card for {dest} failed, "
                           f"using the template — {e}")
            return model_card(spec.id, spec.version, description, ev.scores)

    async def publish_due_kings(self, current_block: int) -> None:
        """Make king copies public once their private window ends, dethroned or not."""
        for king in store.kings_due_for_publish(self._db, current_block):
            try:
                await asyncio.to_thread(king_repo.publish, king["copy_repo"], validator_settings.HF_KING_TOKEN)
            except Exception as e:
                logger.warning(f"Publishing {king['copy_repo']} failed, retry next tick — {e}")
                continue
            store.mark_published(self._db, king["id"])
            logger.info(f"📢 Published king copy {king['copy_repo']}")

    async def _live_kings(self, current_block: int) -> list[dict]:
        """Leader reads its own store; a follower asks the leader, so both pay the same kings."""
        if self.mode == "leader":
            return store.live_kings(self._db, current_block)
        return await asyncio.to_thread(self._leader_client.get_kings)

    async def _compute_and_set_aggregate_weights(self, current_block: int) -> None:
        """
        Pay each live competition's emission_weight to its king, burn the rest
        to uid 0, and push the result to chain. No live competition burns it all.
        """
        from competition.scoring import aggregate_competition_weights

        kings = await self._live_kings(current_block)
        hotkey_weights = aggregate_competition_weights(
            [(k["emission_weight"], k["king_hotkey"]) for k in kings], set(self.metagraph.hotkeys),
        )
        hotkey_to_uid = {hk: uid for uid, hk in enumerate(self.metagraph.hotkeys)}
        uid_weights = {hotkey_to_uid[hk]: w for hk, w in hotkey_weights.items()}
        logger.info(f"Kings of {len(kings)} live competitions: "
                    f"{[(k['competition_id'], (k['king_hotkey'] or 'none')[:8]) for k in kings]}")

        # bt.set_weights only rescales among submitted uids — it never tops up
        # a shortfall on its own, so any unallocated share (seed kings, empty
        # hills, deregistered kings) must be burned to uid 0 explicitly.
        remainder = 1.0 - sum(uid_weights.values())
        if remainder > 1e-9:
            uid_weights[0] = uid_weights.get(0, 0.0) + remainder
            logger.info(f"Burning unallocated weight {remainder:.4f} to uid 0")

        await self.set_weights(weights=uid_weights)

    async def weight_loop(self):
        """Weight loop — pays live kings and burns the rest. Copies weights from
        chain only when the round fails (e.g. a follower can't reach the leader)."""
        loop_count = 0
        logger.info(f"🔄 Starting weight loop for validator {self.hotkey[:8]}")

        while True:
            loop_count += 1
            try:
                logger.debug(f"Weight loop iteration {loop_count} starting")
                self.metagraph = await asyncio.to_thread(self.subtensor.subnets.metagraph, common_settings.NETUID)
                current_block = await asyncio.to_thread(get_current_block, self.subtensor)

                await self._compute_and_set_aggregate_weights(current_block)

                logger.debug(f"Weight loop iteration {loop_count} completed successfully")

            except Exception as e:
                if isinstance(e, requests.RequestException):  # follower: leader unreachable
                    logger.warning(f"Leader unreachable, copying weights from chain: {e}")
                else:
                    logger.exception(f"Error in weight loop iteration {loop_count}: {e}")
                try:
                    await self.set_weights(weights=await asyncio.to_thread(self.copy_weights_from_chain))
                except Exception:
                    pass

            finally:
                logger.info(
                    f"💤 Weight submission loop sleeping for {validator_settings.WEIGHT_SUBMIT_INTERVAL} seconds 💤"
                )
                await asyncio.sleep(validator_settings.WEIGHT_SUBMIT_INTERVAL)

    def serve_axon(self):
        """Publish a placeholder axon (0.0.0.0) so the hotkey shows as serving.
        Nothing listens on it; failures (unregistered, rate limit) are non-fatal."""
        if not (common_settings.BITTENSOR and self.subtensor):
            return
        try:
            result = self.subtensor.execute(
                bt.ServeAxon(
                    netuid=int(common_settings.NETUID),
                    ip="0.0.0.0",
                    port=validator_settings.VALIDATOR_HEALTH_PORT,
                ),
                self.wallet,
            )
            # execute() reports chain rejections via result.success, it doesn't raise
            if result.success:
                logger.info("📡 Published axon 0.0.0.0 to chain")
            else:
                logger.warning(f"serve_axon rejected by chain (non-fatal): {result.message}")
        except Exception as e:
            logger.warning(f"serve_axon failed (non-fatal): {e}")

    async def run_validator(self):
        logger.info(f"🚀 Starting validator (mode={self.mode})")
        self.serve_axon()
        # Start the healthcheck server
        if validator_settings.LAUNCH_HEALTH:
            await self._start_health_server()
            logger.info(f"🏥 Health server started for validator {self.hotkey[:8]}")
        else:
            logger.warning(
                "⚠️ Validator healthcheck API not configured in settings (VALIDATOR_HEALTH_PORT missing). Skipping."
            )

        if self.mode == "leader":
            await self._start_leader_api()

        loops = {"weight_loop": self.weight_loop}
        if self.mode == "leader":
            loops["leader_loop"] = self._leader_loop
        self._tasks: dict[str, asyncio.Task] = {}
        restarts = {name: 0 for name in loops}
        max_restarts = 10

        # The loops run forever; a finished task means it crashed. Restart it,
        # and give up (exit, so the supervisor restarts us) after max_restarts.
        while True:
            for name, loop in loops.items():
                task = self._tasks.get(name)
                if task is not None and task.done():
                    error = None if task.cancelled() else task.exception()
                    logger.opt(exception=error).error(f"❌ {name} stopped: {error!r}")
                    restarts[name] += 1
                    if restarts[name] >= max_restarts:
                        raise RuntimeError(f"{name} exceeded {max_restarts} restarts") from error
                if task is None or task.done():
                    logger.info(f"🔄 Starting {name} (restarts: {restarts[name]})")
                    self._tasks[name] = asyncio.create_task(loop())
            await asyncio.wait(self._tasks.values(), return_when=asyncio.FIRST_COMPLETED)
            await asyncio.sleep(5)

    async def set_weights(self, weights: dict[int, float]):
        """Sets the validator weights to the metagraph hotkeys."""
        logger.info("Attempting to set weights to Bittensor.")
        if not common_settings.BITTENSOR:
            logger.warning("Bittensor is not enabled, skipping weight submission")
            return

        if not weights:
            logger.warning("No weights to submit, skipping")
            return

        try:
            uids, scores = zip(*weights.items())
            scores = np.array(scores)

            if np.isnan(scores).any():
                logger.warning("Scores contain NaN values. Replacing with 0.")
                scores = np.nan_to_num(scores, 0)

            if np.sum(scores) == 0:
                logger.warning("All scores are zero, skipping weight submission")
                return

            weight_dict = dict(zip(uids, scores.tolist()))
            logger.info(f"Setting weights for {len(weight_dict)} miners")
            logger.debug(f"Weight details: {weight_dict}")

            # The pool now and then drops a weights extrinsic on revalidation ("Extrinsic
            # invalid"); it never landed, so one retry a block later is safe. If it did
            # land, the SDK's rate-limit preflight refuses the retry.
            for attempt in (1, 2):
                try:
                    # Waits for finalization (tens of seconds on mainnet): off the event loop.
                    result = await asyncio.to_thread(
                        bt.set_weights,
                        int(common_settings.NETUID),
                        weight_dict,
                        wallet=self.wallet,
                        network=common_settings.NETWORK,
                        version_key=common_settings.__SPEC_VERSION__,
                    )
                    break
                except bt.ChainError as e:
                    if attempt == 2 or "extrinsic invalid" not in str(e).lower():
                        raise
                    logger.warning(f"Weights extrinsic dropped ({e}), retrying in 12s")
                    await asyncio.sleep(12)

            if result.success:
                logger.success("Successfully submitted weights to Bittensor.")
                logger.debug(f"Response: {result}")
            else:
                logger.error("Failed to submit weights to Bittensor")
                logger.error(f"Response: {result}")

        except Exception as e:
            logger.exception(f"Error submitting weights to Bittensor: {e}")

    def copy_weights_from_chain(self) -> dict[int, float]:
        """Copy weights from the chain to the validator: each validator's submitted
        weight row, stake-weighted-averaged across validators into one consensus
        weight per miner uid."""
        self.metagraph = self.subtensor.subnets.metagraph(common_settings.NETUID)
        validators = self.metagraph.validators

        if not validators:
            logger.warning("No valid indices found in metagraph, returning empty weights")
            return {}

        weight_rows = self.subtensor.weights.weights(int(common_settings.NETUID))
        total_stake = sum(v.total_stake.alpha for v in validators)
        if total_stake == 0:
            logger.warning("Validators have zero total stake, returning empty weights")
            return {}

        consensus: dict[int, float] = {}
        for validator in validators:
            row = weight_rows.get(validator.uid, {})
            stake_fraction = validator.total_stake.alpha / total_stake
            for miner_uid, fraction in row.items():
                consensus[miner_uid] = consensus.get(miner_uid, 0.0) + stake_fraction * fraction

        return consensus

    async def get_validator_status(self) -> dict:
        """Get current validator status for monitoring, including task states."""
        status = {
            "hotkey": self.hotkey[:8] if hasattr(self, "hotkey") else "N/A",
            "available": self.available,
            "last_heartbeat": self._last_heartbeat,
            "uptime": time.time() - self._last_heartbeat if self._last_heartbeat > 0 else 0,
        }

        for name, task in getattr(self, "_tasks", {}).items():
            status[f"{name}_running"] = not task.done()
        return status
