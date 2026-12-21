"""
Submit a model to the leader validator, signed by your hotkey.
"""
import json
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import requests
import typer
from bittensor import http_auth
from pydantic import ValidationError
from rich.console import Console
from rich.panel import Panel

from cli.utils.config import load_competition_config, save_competition_config
from cli.utils.context import get as get_ctx, leader_head, resolve_competition_or_exit
from common.chain import get_wallet
from common.models.submission import BenchmarkRun, MinerSubmission

console = Console()

SUBMIT_PATH = "/v1/submissions"


def submit(
    coldkey: str = typer.Option(..., "--wallet", "-w", help="Bittensor wallet name"),
    hotkey_name: str = typer.Option("default", "--hotkey", help="Hotkey name"),
    competition_id: str = typer.Option(..., "--competition", "-c", help="Competition ID (e.g. tpn-001)"),
    runs: Optional[str] = typer.Option(None, "--runs", help='JSON benchmark runs e.g. \'[{"b":"mmlu","r":"r1234"}]\''),
    hf_token: Optional[str] = typer.Option(
        None, "--hf-token", envvar="TPN_HF_TOKEN",
        help="Read token for a private repo; the leader uses it once to copy your model. Omit for a public repo.",
    ),
    config_file: Optional[Path] = typer.Option(None, "--config", help="Override config file (JSON)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Prepare the submission but do not send it"),
):
    """Submit your model to a live competition."""
    ctx = get_ctx()
    head = leader_head(ctx)
    if head is None:
        console.print(f"[red]Leader unreachable at {ctx.leader_url}[/red]")
        raise typer.Exit(1)
    spec = resolve_competition_or_exit(ctx, competition_id, head["block"])
    if not spec.is_live(head["block"]):
        console.print(f"[red]{spec.id} v{spec.version} is not live at block {head['block']}.[/red]")
        raise typer.Exit(1)
    host = urlparse(ctx.leader_url).hostname
    if hf_token and urlparse(ctx.leader_url).scheme != "https" and host not in ("localhost", "127.0.0.1"):
        console.print("[red]Refusing to send an HF token to a leader over plain http.[/red]")
        raise typer.Exit(1)

    if config_file is not None:
        try:
            cfg = json.loads(config_file.read_text())
        except (OSError, ValueError) as e:
            console.print(f"[red]Cannot read config file {config_file}: {e}[/red]")
            raise typer.Exit(1)
    else:
        cfg = load_competition_config(coldkey, hotkey_name, competition_id)

    missing = [f for f in ("repository", "file", "file_sha256", "huggingface_revision") if not cfg.get(f)]
    if missing:
        console.print(
            f"[red]Missing upload data: {', '.join(missing)}[/red]\n"
            f"[dim]Run `tpn upload --wallet {coldkey} --hotkey {hotkey_name} --competition {competition_id} ...` first.[/dim]"
        )
        raise typer.Exit(1)

    parsed_runs = _resolve_runs(runs, cfg, spec)
    if parsed_runs is None:
        raise typer.Exit(1)
    submission = MinerSubmission(
        competition_id=spec.id, version=spec.version, runs=parsed_runs,
        repository=cfg["repository"], file=cfg["file"], file_sha256=cfg["file_sha256"],
        huggingface_revision=cfg["huggingface_revision"],
    )

    console.print(Panel(
        f"Wallet:         [cyan]{coldkey}[/cyan] / [cyan]{hotkey_name}[/cyan]\n"
        f"Competition:    [cyan]{spec.id}[/cyan] v{spec.version} — {spec.name}\n"
        f"Repo:           [cyan]{submission.repository}[/cyan] ({'private, token sent' if hf_token else 'public'})\n"
        f"File:           [dim]{submission.file}[/dim]\n"
        f"Rev:            [dim]{submission.huggingface_revision}[/dim]\n"
        f"SHA256:         [dim]{submission.file_sha256[:24]}...[/dim]\n"
        f"Benchmark runs: [dim]{', '.join(f'{r.b}:{r.r}' for r in parsed_runs)}[/dim]",
        title="Submission", border_style="cyan",
    ))

    cfg["runs"] = [{"b": r.b, "r": r.r} for r in parsed_runs]
    save_competition_config(coldkey, hotkey_name, competition_id, cfg)
    if dry_run:
        console.print("[yellow]Dry run — not sent[/yellow]")
        return
    if not typer.confirm("Submit?"):
        raise typer.Exit(0)

    # hf_token is excluded from the model's own serialisation, so add it here.
    body = json.dumps({**submission.model_dump(mode="json"), "hf_token": hf_token}).encode()
    wallet = get_wallet(coldkey=coldkey, hotkey=hotkey_name, wallet_path=ctx.wallet_path)
    headers = http_auth.sign(wallet.hotkey, method="POST", path=SUBMIT_PATH, body=body,
                             receiver_ss58=head["receiver"])
    try:
        resp = requests.post(f"{ctx.leader_url}{SUBMIT_PATH}", data=body, timeout=60,
                             headers={**headers, "Content-Type": "application/json"})
    except requests.RequestException as e:
        console.print(f"[red]Leader unreachable: {e}[/red]")
        raise typer.Exit(1)
    if resp.status_code != 202:
        try:
            error = resp.json().get("error", resp.text)
        except ValueError:
            error = resp.text
        console.print(f"[red]✗ Rejected ({resp.status_code}): {error}[/red]")
        raise typer.Exit(1)

    accepted = resp.json()
    cfg["submission_id"] = accepted["submission_id"]
    save_competition_config(coldkey, hotkey_name, competition_id, cfg)
    console.print(
        f"[green]✓ Submission {accepted['submission_id']} queued at block {accepted['submitted_block']}[/green]\n"
        f"[dim]Track it with: tpn status -w {coldkey} -c {competition_id}[/dim]"
    )


def _resolve_runs(runs_flag: Optional[str], cfg: dict, spec) -> Optional[list]:
    """Run ids from --runs, else the saved config, prompting for any the
    competition needs that are still missing. None on a validation error."""
    raw_runs = None
    if runs_flag is not None:
        try:
            raw_runs = json.loads(runs_flag)
        except json.JSONDecodeError:
            console.print("[red]Invalid JSON for --runs.[/red]")
            return None
        if not isinstance(raw_runs, list) or not all(
            isinstance(r, dict) and isinstance(r.get("b"), str) and isinstance(r.get("r"), str)
            for r in raw_runs
        ):
            console.print('[red]--runs must be a JSON array of {"b": str, "r": str} objects.[/red]')
            return None
    raw_runs = list(raw_runs or cfg.get("runs") or [])

    provided = {r["b"] for r in raw_runs}
    for name in spec.run_names:
        if name not in provided:
            run_id = typer.prompt(f"  Run id for {name}", default="", show_default=False).strip()
            if not run_id:
                console.print(f"[red]{spec.id} needs a '{name}' run. Run `tpn benchmark` first.[/red]")
                return None
            raw_runs.append({"b": name, "r": run_id})

    try:
        return [BenchmarkRun(b=r["b"], r=str(r["r"]).strip()) for r in raw_runs]
    except ValidationError as e:
        console.print(f"[red]Invalid run id: {e.errors()[0]['msg']}[/red]")
        return None
