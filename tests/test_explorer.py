"""Tests against real data files, with an optional fully offline Chromium run."""

import csv
import hashlib
import json
import os
import runpy
import subprocess
from pathlib import Path
from typing import Any, cast

import pytest

from mirage.explorer import _write_snapshot, build


def _read(page: Path) -> dict[str, Any]:
    text = page.read_text(encoding="utf-8")
    return cast(
        dict[str, Any],
        json.loads(
            text.split('<script id="evidence" type="application/json">', 1)[1].split(
                "</script>", 1
            )[0]
        ),
    )


def test_rebuild_and_provenance(tmp_path: Path) -> None:
    table = tmp_path / "claims.csv"
    table.write_text(
        "locator,proposition,verdict,basis,scope or discriminating check,report_page\n"
        "Audit,Check,Scoped,Table 1,Original maps,12\n",
        encoding="utf-8",
    )
    (tmp_path / "Review.md").write_text(
        "# Example\n## 12. A section\nEvidence\n## 13. Next\n", encoding="utf-8"
    )
    page = tmp_path / "site" / "explorer.html"
    build(page, [], [], tmp_path)
    bundle = _read(page)
    assert bundle["files"]["claims"] == [
        "claims.csv",
        hashlib.sha256(table.read_bytes()).hexdigest(),
        1,
    ]
    assert bundle["tables"]["claims"][1][0][1] == "Check"
    assert bundle["sections"]["12"] == "12. A section\nEvidence"
    assert bundle["sections"]["13"] == "13. Next"
    assert bundle["tables"]["replay"] == [[], []]
    initial = page.read_bytes()
    build(page, [], [], tmp_path)
    assert initial == page.read_bytes()


def test_escaped_partial_campaign(tmp_path: Path) -> None:
    page = tmp_path / "empty.html"
    name = "</script><script>alert(1)</script>"
    records = [{"arm": name, "accuracy": 0.0}, {"arm": "failed", "error": float("nan")}]
    build(page, [{"name": name}], records, tmp_path / "missing")
    raw = page.read_text(encoding="utf-8")
    assert name not in raw
    assert "script src=" not in raw and "default-src 'none'" in raw
    data = _read(page)
    assert data["results"] == [
        ["arm", "accuracy", "error"],
        [[name, 0.0, None], ["failed", None, None]],
    ]
    assert data["worlds"][0]["name"] == name
    assert not data["files"]


def _examples(track="symbolic") -> list[dict[str, Any]]:
    return [
        dict(
            world="rooms-80-5-0",
            split="development",
            track=track,
            seed=seed,
            status="complete",
            study=study,
            arm=arm,
            updates=2000,
            fresh_mass=score,
            denominator=240,
            input_sha256=f"train-{seed}",
            probe_sha256=f"test-{seed}",
        )
        for seed in range(5)
        for study, arm, score in (
            ("mechanism", "logit", 0.5),
            ("prospective", "post", seed / 4),
            ("prospective", "post_match", 0.55),
            ("prospective", "post_shuffle_match", 0.60),
        )
    ]


def test_development_design(tmp_path: Path) -> None:
    page = tmp_path / "dev.html"
    rows = _examples()
    visual = _examples("visual")
    visual[1]["updates"] = 4
    visual[5]["status"] = "numerical_failure"
    visual[9].pop("fresh_mass")
    visual[13]["reused_from"] = "mechanism/logit"
    rows.append(dict(rows[1], split="heldout", fresh_mass=0.833))
    build(page, [], rows + visual, tmp_path)
    assert (
        "0.833"
        not in page.read_text()
        .split('<script id="evidence" type="application/json">')[1]
        .split("</script>")[0]
    )
    dev = _read(page)["development"]
    assert len(dev["summaries"]) == 30 and len(dev["pairs"]) == 150
    assert dev["summaries"][0]["mean_difference"] == 0
    assert all(
        r["metric_id"] == "fixed_pair_mass"
        and r["scoring_split"] == "cal91001_weights91002"
        and r["unit"] == "fraction"
        and r["denominator"] == 240
        for r in dev["pairs"]
    )
    assert [r["difference"] for r in dev["pairs"][:5]] == [-0.5, -0.25, 0, 0.25, 0.5]
    assert dev["summaries"][3]["mean_difference"] == pytest.approx(-0.05)
    incomplete = [r for r in dev["summaries"] if r["track"] == "visual"][0]
    assert incomplete["seeds"] == 1 and incomplete["mean_difference"] is None
    assert [
        r["comparison_status"]
        for r in dev["pairs"]
        if r["track"] == "visual"
        and r["comparison"] == "prospective/post"
        and r["reference"] == "mechanism/logit"
    ] == ["short horizon", "numerical_failure", "missing score", "absent", "complete"]
    with pytest.raises(ValueError, match="duplicate"):
        build(page, [], rows + [rows[0]], tmp_path)
    with pytest.raises(ValueError, match="unexpected development seed"):
        build(page, [], [dict(rows[0], seed=-1)], tmp_path)
    with pytest.raises(ValueError, match="incompatible"):
        build(page, [], [rows[0], dict(rows[1], probe_sha256="other")], tmp_path)


def test_exchange_support(tmp_path: Path) -> None:
    page = tmp_path / "dev.html"
    old = dict(_examples()[0], study="local", arm="exchange", exchange_rows=24)
    entry = dict(
        old,
        seed=1,
        exchange_estimated=19,
        exchange_no_candidates=1,
        exchange_no_feasible_swap=2,
        exchange_equal_budgets=2,
    )
    build(page, [], [old, entry], tmp_path)
    exchange = _read(page)["development"]["exchange"]
    assert len(exchange) == 10
    assert exchange[0]["status"] == "counts unavailable"
    assert exchange[1]["estimated"] == 19
    assert exchange[2]["status"] == "absent"
    for bad in (
        dict(entry, exchange_estimated=20),
        dict(entry, exchange_no_candidates=-1),
        dict(entry, exchange_rows=25),
    ):
        with pytest.raises(ValueError, match="inconsistent exchange"):
            build(page, [], [bad], tmp_path)


@pytest.mark.skipif(
    not os.getenv("MIRAGE_CHROMIUM"),
    reason="set MIRAGE_CHROMIUM to an installed Chromium executable",
)
def test_browser_offline(tmp_path: Path) -> None:
    page = tmp_path / "offline.html"
    worlds = [
        {
            "name": "one",
            "family": "tiny",
            "split": "development",
            "obs": [0, 0],
            "succ": [[0, 1, 1], [1, 0, 0]],
            "track": "symbolic",
        }
    ]
    rows = [
        {
            "world": "one",
            "study": "case",
            "track": "symbolic",
            "split": "development",
            "seed": 0,
            "status": "complete",
            "arm": arm,
            "fresh_mass": score,
            "denominator": 6,
            "accuracy": score,
            "active": 2 if arm == "logit" else 3,
            "masked_next_bits": 0.4,
            "timing_scope": "single" if arm == "logit" else "group",
            "train_seconds": 1.25,
            "seconds": 2.5,
            "diagnostic": {
                "edges": [[0, 1, 1, 0.8]],
                "clones": [[0, 0, 3]],
                "trace": [[0, 0.1, 0.1], [1, 0.05, 0.02]],
            },
        }
        for arm, score in [("logit", 0.4), ("root", 0.51)]
    ]
    history = Path(os.environ.get("MIRAGE_ARCHIVE", str(tmp_path)))
    build(page, worlds, rows + _examples("visual"), history)
    check = """
for (const k of Object.keys(tabs)){
  page=k;render();
  if (!$('main').querySelector('h1')||document.documentElement.scrollWidth>innerWidth)
     throw Error(k);
}
if(Object.keys(tabs).length!==9||document.querySelectorAll('#jump option').length!==9)throw Error('navigation');
page='development';render();
if(exportsMap['seed-pairs'].length!==10||exportsMap['five-seed-means'].length!==30)throw Error('development coverage');
if(exportsMap['symbolic-seed-omissions']||exportsMap['visual-seed-omissions'].length!==5)throw Error('incomplete omission guard');
if(Math.abs(exportsMap['visual-seed-omissions'][0].remaining_mean-0.125)>1e-10)throw Error('seed omission');
if(!document.querySelector('.tracks').innerText.includes('Withheld')||document.querySelectorAll('.seedplot i').length!==5)throw Error('complete-five rule');
document.querySelector('[data-value="Matched post versus matched shuffle"]').click();
if(Math.abs(exportsMap['seed-pairs'][5].difference+0.05)>1e-10)throw Error('matched shuffle');
for(const d of document.querySelectorAll('main details'))d.open=true;
if(document.documentElement.scrollWidth>innerWidth)throw Error('development overflow');
page='benchmark';render();
if(exportsMap['benchmark-pairs'].length!==1)throw Error('pairs');
if(exportsMap['complete-worlds'][0].complete_five_mean!==null)throw Error('incomplete worlds');
const mass=exportsMap['benchmark-pairs'][0];
if(mass.metric_id!=='fixed_pair_mass'||mass.left_denominator!==6||mass.unit!=='fraction'||mass.split!=='development')throw Error('benchmark metadata');
if(!$('f-metric').innerText.includes('Masked next loss · probe')||$('f-metric').innerText.includes('All-pairs'))throw Error('probe options');
V.metric='accuracy';render();
const rate=exportsMap['benchmark-pairs'][0];
if(rate.metric_id!=='active_clone_accuracy'||rate.denominator!==null||rate.left_denominator===rate.right_denominator)throw Error('learner-specific denominators');
V.metric='single_train_seconds';render();
if(exportsMap['benchmark-pairs']||exportsMap['run-register'][0].seconds!==2.5||exportsMap['run-register'][0].single_train_seconds!==1.25)throw Error('clock scopes');
if(exportsMap['selected-fits'].find(r=>r.arm==='root').single_train_seconds!==null)throw Error('group clock');
if(!worldSummary([0,1,2,3,4].map(seed=>({world:'x',seed,difference:0.12})),'fresh_mass').includes('+12.00 pp'))throw Error('equal world');
if(!floorplan({cells:[[0,0]],obs:[0,1,2,0],succ:[[0],[1],[2],[3]]},0).includes('cell 0'))throw Error('headings');
page='maps';render();document.querySelector('[data-key="pose"][data-value="1"]').click();
if(V.pose!=='1')throw Error('map');
page='trace';render();
if(document.querySelectorAll('main svg').length!==2)throw Error('trace');
if(H.replay.length===1050){
  page='overview';render();
  if(document.querySelectorAll('.mastside title').length!==25||!$('main').innerText.includes('25 of 25'))throw Error('paired overview');
  page='replay';render();
  const omissions=exportsMap['replay-omissions'];
  if(omissions.length!==10||!omissions.every(r=>r.pairs_omitted===5))throw Error('layout and seed omissions');
  const omit=omissions[0],direct=exportsMap['matched-replay'].filter(q=>q.world!==omit.omitted);
  if(Math.abs(mean(direct.map(q=>q.difference))-omit.remaining_mean)>1e-12)throw Error('incorrect omission');
  if(layoutPanel(direct.slice(1),'accuracy').includes('Export omissions'))throw Error('incomplete grid');
  if(!$('main').innerText.includes('+14.37 pp'))throw Error('replay');
  document.querySelector('[data-value="coherent,DDD"]').click();
  if(!$('main').innerText.includes('91.02%'))throw Error('joint');
  page='probes';render();
  if(document.querySelectorAll('main polyline').length!==4)throw Error('branches');
  V.window='late';V.mode='relative';render();
  const late=exportsMap['checkpoint-window'];
  if(late.length!==4||!late.every(r=>r.step>=200&&r.LL===0))throw Error('relative checkpoint axis');
  document.querySelector('[data-key="stage"][data-value="500"]').click();
  if(V.stage!=='500')throw Error('stage');
  document.querySelector('[data-key="reset"]').click();
  if(exportsMap['checkpoint-window'].length!==7||V.mode!=='raw')throw Error('reset');
  page='claims';render();
  if(exportsMap['assessment-counts'].reduce((z,r)=>z+r.claims,0)!==80)throw Error('verdict counts');
  if(exportsMap.claims.length!==80)throw Error('claims');
}
document.body.textContent='INTERACTIONS VERIFIED';
"""
    _exercise_browser(tmp_path, page, check)


def _exercise_browser(tmp_path: Path, page: Path, check: str) -> None:
    # Some Chrome builds silently clamp a 375px top-level window to 500px.
    # Embed the snapshot in exact-width documents and assert the widths in the page.
    frame = page.read_text(encoding="utf-8").replace(
        "</body>",
        "<script>try {"
        + check
        + "} catch(e) { document.body.textContent='FAIL '+e.message; }</script></body>",
    )
    embedded = json.dumps(frame, ensure_ascii=False).replace("<", r"\u003c")
    page.write_text(
        """<!doctype html><meta charset="utf-8"><body><main></main><script>
const html="""
        + embedded
        + """;
for(const size of [375,1360]){
 const iframe=document.createElement('iframe');
 iframe.width=String(size); iframe.height='950';
 iframe.onload=()=>{
   const doc=iframe.contentDocument;
   const result=doc.body.innerText.trim().slice(0,100);
   const line=document.createElement('p');
   line.textContent=iframe.contentWindow.innerWidth+' '+result;
   document.querySelector('main').appendChild(line);
   iframe.remove();
 };
 iframe.srcdoc=html; document.body.appendChild(iframe);
}
document.currentScript.remove();
</script></body>""",
        encoding="utf-8",
    )
    # Chromium helper processes sometimes retain inherited pipes after exit.
    outfile = tmp_path / "rendered.html"
    errfile = tmp_path / "browser.log"
    with outfile.open("wb") as out, errfile.open("wb") as err:
        run = subprocess.run(
            [
                os.environ["MIRAGE_CHROMIUM"],
                "--headless",
                "--disable-gpu",
                "--disable-background-networking",
                "--no-first-run",
                "--disable-extensions",
                "--disable-sync",
                "--disable-component-update",
                f"--user-data-dir={tmp_path / 'profile'}",
                "--window-size=1440,1024",
                "--dump-dom",
                page.as_uri(),
            ],
            stdout=out,
            stderr=err,
            timeout=120,
        )
    output = outfile.read_bytes()
    tail = errfile.read_bytes()[-500:]
    for width in (375, 1360):
        assert f"<p>{width} INTERACTIONS VERIFIED</p>".encode() in output, (
            output[:400],
            tail,
        )
    assert run.returncode == 0, tail


def _review() -> dict[str, Any]:
    return runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/review_explorer.py")
    )


def test_fixed_review_guards(tmp_path: Path) -> None:
    runner = _review()
    for name in runner["CHECKSUMS"]:
        runner["_read"](runner["DATA"], name, {})
    sample = tmp_path / "observability" / "worlds.csv"
    sample.parent.mkdir()
    sample.write_text("world,horizon\nunknown,3\n")
    with pytest.raises(ValueError, match="fixed review file changed"):
        runner["_observability"](tmp_path, {}, [])
    out = tmp_path / "review.html"
    with pytest.raises(ValueError, match="development only"):
        _write_snapshot(out, [], [{"split": "heldout"}], tmp_path, review={})
    assert not out.exists()


def test_fixed_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the real design and inputs, replace all 2,400 loss measurements."""
    runner = _review()
    root = tmp_path / "data"
    for path in runner["CHECKSUMS"]:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((runner["DATA"] / path).read_bytes())
    file = "transfer/observations.csv"
    source = root / file
    with source.open(newline="") as f:
        rows = list(csv.DictReader(f))
    script = runner["TRANSFER"]
    assert len(rows) == 2400
    for r in rows:
        i = script["WORLDS"].index(r["world"])
        r["bits"] = str(
            {
                "post": 1.003 if i < 10 else 0.99,
                "shared_logit": 1.010,
                "shared_post": 1.008,
                "restore": 0.99 if r["horizon"] == "65" else 1.002,
            }.get(r["arm"], 1.0)
        )
        r["replicate_bits"] = "1.0"
    with source.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    script["export"](source, source.parent)
    runner["build_snapshot"].__globals__["DATA"] = root
    page = tmp_path / "synthetic.html"
    with pytest.raises(ValueError, match="fixed review file changed"):
        runner["build_snapshot"](page, tmp_path, preview=True)
    # Use a private, test-only copy of the manifest in this runpy namespace.
    runner["CHECKSUMS"][file] = hashlib.sha256(source.read_bytes()).hexdigest()
    # The synthetic observations are not a signed release. Exercise the
    # history gate separately while asserting the release gate runs first.
    calls: list[str] = []
    load_script = runpy.run_path

    def gate_for_fixture(path: str) -> dict[str, Any]:
        if Path(path).name == "release_gate.py":
            return {"verify": lambda: calls.append(path)}
        return load_script(path)

    with monkeypatch.context() as patch:
        patch.setattr(runpy, "run_path", gate_for_fixture)
        with pytest.raises(ValueError, match="verified history"):
            runner["build_snapshot"](page, tmp_path)
    assert [Path(p).name for p in calls] == ["release_gate.py"]
    assert not page.exists()
    runner["build_snapshot"](page, tmp_path, preview=True)
    payload = _read(page)
    assert len(payload["results"][1]) == 371
    extension = payload["review"]
    assert len(extension["files"]) == 14 and file in extension["files"]
    tables = extension["tables"]
    assert "observations" not in tables
    columns, records = tables["rc4"]
    checks = [dict(zip(columns, row, strict=True)) for row in records]
    assert len(checks) == 32 and {r["split"] for r in checks} == {"development"}
    assert all(r["source"] in extension["files"] for r in checks)
    assert next(
        r["gain"]
        for r in checks
        if r["track"] == "symbolic"
        and r["cohort"] == "grids"
        and r["contrast"] == "proportional"
    ) == pytest.approx(-11.7502493)
    assert next(
        r["gain"]
        for r in checks
        if r["track"] == "visual"
        and r["cohort"] == "gru"
        and r["contrast"] == "joint_mask"
    ) == pytest.approx(163.829919)
    assert next(
        r["gain"]
        for r in checks
        if r["track"] == "symbolic"
        and r["metric_id"] == "pose_complete_mass"
        and r["contrast"] == "post"
    ) == pytest.approx(-4.12, abs=0.005)
    assert len(tables["known_worlds"][1]) == 168
    assert len(tables["known_image_placement"][1]) == 24
    labels, values = tables["reversals"]
    assert len(values) == 144
    first = dict(zip(labels, values[0], strict=True))
    assert first["shared"] == pytest.approx(2)
    assert first["baseline_shift"] == pytest.approx(-10)
    assert first["shared_vs_free_logit"] == pytest.approx(-8)
    summary = source.with_name("summary.csv")
    summary.write_text(summary.read_text() + "\n")
    with pytest.raises(ValueError, match="recomputed table differs"):
        runner["_movement"](root, {})
    if not os.getenv("MIRAGE_CHROMIUM"):
        return
    check = """
if(Object.keys(tabs).length!==11) throw Error('missing review views');
for(const k of ['overview','movement','observability','sources']){
  page=k;render();
  for(const d of document.querySelectorAll('main details'))d.open=true;
  if(!$('main').querySelector('h1')||document.documentElement.scrollWidth>innerWidth)throw Error(k);
}
if(exportsMap['review-files'].length!==14)throw Error('source inventory');
page='benchmark';render();
if($('f-metric').querySelectorAll('option').length!==9||$('f-metric').innerText.includes('training'))throw Error('absent metrics');
if(!exportsMap['selected-fits'].some(r=>r.seconds>0)||exportsMap['selected-fits'].some(r=>ok(r.single_train_seconds)))throw Error('legacy clocks');
V.study='local';render();
if($('f-metric')||!exportsMap['selected-fits'].length)throw Error('local groups');
page='movement';render();
const layouts=exportsMap['movement-layouts'];
if(exportsMap['rc4-checks'].length!==16||!$('main').innerText.includes('-11.75'))throw Error('RC4 checks');
if(!layouts.every(r=>r.denominator===8192&&r.metric_id==='next_bits'&&r.scoring_split==='probe'&&r.split==='development'))throw Error('probe metadata');
if(layouts.length!==12||!layouts.every(r=>Math.abs(r.value+8)<1e-9))throw Error('baseline bridge');
if(!$('main').innerText.includes('10 / 12'))throw Error('reversal count');
const restored=exportsMap['movement-restoration'].filter(r=>r.contrast==='restore');
if(restored.length!==2||Math.abs(restored[0].mean-10)>1e-9||Math.abs(restored[1].mean+2)>1e-9)throw Error('restoration timing');
document.querySelector('[data-key="contrast"][data-value="interaction"]').click();
if(Math.abs(exportsMap['movement-layouts'][0].value-5)>1e-9)throw Error('interaction');
document.querySelector('[data-key="contrast"][data-update="200"][data-value="restore"]').click();
if(V.horizon!=='200'||V.contrast!=='restore')throw Error('timed restoration link');
V.track='visual';V.metric='fresh_mass';render();
if(exportsMap['movement-budgets'].length!==10||exportsMap['movement-layouts'][0].unit!=='pp')throw Error('map score');
if(!exportsMap['movement-layouts'].every(r=>r.denominator===3*Number(r.world.split('-')[1])&&r.metric_id==='fixed_pair_mass'))throw Error('fixed pair metadata');
if(Object.keys(exportsMap['movement-contrasts'][0].denominators_by_world).length!==12)throw Error('layout denominators');
if(!exportsMap['rc4-checks'].every(r=>r.track==='visual'))throw Error('RC4 track');
V.horizon='65';render();
if(V.metric!=='bits')throw Error('early map scores');
V.metric='replicate_bits';render();
if(!exportsMap['movement-layouts'].every(r=>r.pattern==='tie'))throw Error('tied probes');
page='observability';render();
if(exportsMap['known-dynamics'].length!==7||exportsMap['known-placement'].length!==12)throw Error('profile');
if(!ok(exportsMap['known-placement'][0].rgb_accuracy))throw Error('frame-preserving check');
V.world='rooms-80-5-0';V.shuffle='poses';V.metric='entropy_bits';V.steps='1';render();
const curve=exportsMap['known-dynamics'], control=exportsMap['known-placement'];
if(control.length!==1||control[0].horizon!==1||'rgb_accuracy' in control[0])throw Error('pose assignment');
if(exportsMap['known-structure'].length!==2||Math.abs(curve[0].visual_gain-curve[0].symbolic+curve[0].visual)>1e-9)throw Error('entropy gain');
document.body.textContent='INTERACTIONS VERIFIED';
"""
    _exercise_browser(tmp_path, page, check)
