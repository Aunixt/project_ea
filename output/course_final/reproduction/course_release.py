"""Build the complete group hand-in from the experiment checkout and the local class assets."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
FINAL = ROOT/"output/course_final"
GROUP = "第三小组-移动机器人避障导航"
PDF = "项目研究报告.pdf"
MOVIE = "演示视频.mp4"


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", *args], cwd=cwd)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def utf(path):
    return path.read_text(encoding="utf-8")


def records(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def cross_parameters():
    root = ROOT/"results/cross_20261225"
    params = {}
    for p in sorted((root/"raw").glob("cross_*.zip")):
        with ZipFile(p) as z:
            for row in records(z.read(p.stem + "/episodes.csv")):
                tag = (p.stem, row["trace_id"])
                require(tag not in params, tag)
                json.loads(row["parameters_json"])
                params[tag] = row["parameters_json"]
    data = records((root/"episodes.csv").read_bytes())
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=[*data[0], "parameters_json"])
    writer.writeheader()
    for r in data:
        r["parameters_json"] = params.pop((r["batch"], r["trace_id"]))
        writer.writerow(r)
    require(not params and len(data) == 1010, "cross join incomplete")
    return buf.getvalue().encode("utf-8-sig")


def collect_backends(put, base):
    folder = "project/third_party/"
    for repo, revision, directory, package, patch in [
        ("NeuPAN", "d225c3862654ade30ccd19455997f615a689a670", "NeuPAN", "neupan", "neupan/robot.patch"),
        ("EXACT-mppi", "fcd3989eecb2f26e113dfe81ec192895301e558e", "EXACT_MPPI_core", "exact_mppi", "exact_mppi/circle.patch"),
    ]:
        checkout = base/"tmp/ml-backends"/repo
        require(git("rev-parse", "HEAD", cwd=checkout).decode().strip() == revision, repo)
        source = checkout if repo == "NeuPAN" else checkout/directory
        git("apply", "--check", "--reverse", str(ROOT/"navlab/methods"/patch), cwd=checkout)
        changed = set(git("diff", "--name-only", "HEAD", cwd=checkout).decode().splitlines())
        targets = set(re.findall(r"^\+\+\+ b/(.*)$", utf(ROOT/"navlab/methods"/patch), re.M))
        require(changed == targets, f"Check patch set: {repo} {changed ^ targets}")
        put(folder + directory + "/LICENSE", (source/"LICENSE").read_bytes())
        for path in sorted((source/package).rglob("*.py")):
            blob = path.read_bytes()
            rel = path.relative_to(checkout).as_posix()
            modified = rel in changed
            if path.name == "initial_path.py" and package == "neupan":
                old = b"math.hypot(x2 - x1, y2 - y1)"
                require(blob.count(old) == 1, "Check NumPy adapter")
                blob = blob.replace(old, b"math.hypot((x2 - x1).item(), (y2 - y1).item())")
                modified = True
            if modified:
                blob = b"# Modified for the group 3 IR-SIM navigation assignment, 2026-12-29. See third_party/README.md.\n" + blob
            put(folder + directory + "/" + path.relative_to(source).as_posix(), blob)
        if package == "exact_mppi":
            name = "example/map3_tshape/planner.yaml"
            put(folder + directory + "/" + name, (source/name).read_bytes())
    put(folder+"README.md", """# 点云后端源码与许可

为复现本组实验，保留以下两个项目实际调用的 Python 源码、参数模板及各自的 GNU GPL v3 许可证，保留原作者版权和许可声明。改动日期为 2026-12-29（随本次提交整理）。补丁已应用。需安装的外部 Python 软件包见 [完整环境清单](../requirements-course.txt)。

- [NeuPAN](https://github.com/hanruihua/NeuPAN/tree/d225c3862654ade30ccd19455997f615a689a670) 使用 d225c38 的 neupan 包，按 [robot.patch](../navlab/methods/neupan/robot.patch) 更改速度下界和半空间归一化。另将 blocks/initial_path.py 中传入 math.hypot 的单元素数组转为标量，和 course_run.py 的兼容处理相同。[许可](NeuPAN/LICENSE)
- [EXACT-MPPI](https://github.com/caseypen/EXACT-mppi/tree/fcd3989eecb2f26e113dfe81ec192895301e558e) 使用 fcd3989 的 EXACT_MPPI_core/exact_mppi 和 Map 3 的 planner.yaml。按 [circle.patch](../navlab/methods/exact_mppi/circle.patch) 修改圆形距离、轨迹验证与采样控制。[许可](EXACT_MPPI_core/LICENSE)

本组接口、核心算法、训练权重和评测脚本在工程目录，详细说明见 [SOURCES.md](../SOURCES.md)。若使用这里的源码，无需再次应用补丁。
""".encode())


def collect_history(put):
    folder = "开发对照/"
    for short, label, prefix in [("2c66694","DWA","results/dwa_"),
                                  ("c124048","RRT","results/p"),
                                  ("5592d32","点云","results/point_cloud/")]:
        names = git("ls-tree","-r","--name-only",short).decode().splitlines()
        for name in names:
            if name.startswith(prefix) and name.endswith(".csv") and "/pilot/" not in name:
                put(folder+label+"/"+name.removeprefix("results/"), git("show",short+":"+name))
    for name in ("train_circle.py", "model/training_summary.json"):
        put(folder+"点云/neupan/"+name, git("show","5592d32:navlab/methods/neupan/"+name))
    for name in ("APF_REPORT.md","apf_experiment.py","apf_verify.py"):
        source = git("show","0ca922d:"+name)
        if name == "APF_REPORT.md":
            source = source.replace(b"](navlab/methods/apf/README.md)", b"](README.md)").replace(
                b"](SOURCES.md#", b"](../../project/SOURCES.md#")
        put(folder+"APF/"+name, source)
    review = ROOT/"results/apf_recheck_0ca922d"
    put(folder+"APF/README.md", (review/"README.md").read_bytes())
    put(folder+"APF/source.zip", (review/"source.zip").read_bytes())
    for batch in ("primary", "extra"):
        archive = (review/(batch+".zip")).read_bytes()
        put(folder+"APF/"+batch+".zip", archive)
        with ZipFile(io.BytesIO(archive)) as z:
            check = json.loads(z.read(batch+"/verification.json"))
            rows = records(z.read(batch+"/episodes.csv"))
            require(check["passed"] and len(rows) == check["episodes"] == 150, batch)
            require(all(r["parameters_json"] and (int(r["success"]) or r["failure_reason"])
                        and batch+"/traces/"+r["trace_id"]+".npz" in z.namelist() for r in rows), batch)
            for name in ("episodes.csv", "summary.csv", "pairs.csv"):
                put(folder+"APF/"+batch+"/"+name, z.read(batch+"/"+name))
    put(folder+"README.md", """# 开发期实验

长版报告附录 A 中的开发结果与课堂统一评测分开统计。这里保留各分支可查的原始表或说明。历史脚本需使用对应提交的接口。

- APF（0ca922d）保留组员的[实验简报](APF/APF_REPORT.md)、[源码和复核说明](APF/README.md)。[原设计复跑](APF/primary/episodes.csv)与[追加 50 张随机图复跑](APF/extra/episodes.csv)均为提交前按原脚本重新生成的逐次表，计时只代表复跑环境。
- DWA（2c66694）包括预测时域、路径偏离及固定状态对照。
- RRT（c124048）包括四批专项实验。p1 和 p2 中的 4,800 次几何搜索与 1,460 条开发仿真分开计数，追加对照保留在各自子目录。
- 点云（5592d32）包括同速、延迟、配对和静态实验表。训练脚本及摘要来自原分支，使用时按原目录结构放入 navlab/methods/neupan/。

这些资料用于追溯开发过程。三组最终实验与激光扩展的验收入口见[提交说明](../README.md)。
""".encode())


def main(assets=ROOT):
    assets = assets.resolve()
    dest = ROOT/"output/course_final.zip"
    files = {}
    def put(name, blob):
        require(name not in files and blob is not None, name)
        files[name] = blob
    put("README.md", (ROOT/"SUBMISSION.md").read_bytes())
    put(PDF, (FINAL/PDF).read_bytes())
    put(MOVIE, (FINAL/MOVIE).read_bytes())
    put("课堂展示.pptx", (assets/"output/course_presentation/移动机器人避障导航多策略实现与实验评估-第三小组.pptx").read_bytes())
    personal="徐贤天-期末大作业个人报告.pdf"
    put("个人报告/"+personal,(assets/"output/individual_report"/personal).read_bytes())
    text = utf(FINAL/"报告正文.md").split("# 附录　个人贡献与使用来源\n",1)[1]
    text = text.replace("### ", "## ").replace("rrt_*", "`rrt_*`")
    put("成员贡献与使用来源.md", ("# 第三小组 · 个人贡献与使用来源\n"+text+
        "\n[详细分工与复核记录](project/output/course_final/项目研究报告.md) · [开源版本和改动](project/SOURCES.md) · [随包源码及许可](project/third_party/README.md)\n").encode())
    for key, title in [("frontier","激光探索"),("cross","规划与控制")]:
        replay = FINAL/(key+".html")
        if not replay.exists():
            subprocess.run([sys.executable, "-m", "experiments.verify_"+key, "--replay",str(replay)], cwd=ROOT, check=True)
        require(replay.stat().st_size > 1000000, "Truncated replay")
        put("交互回放/"+title+".html",replay.read_bytes())
    collect_backends(put, assets)
    collect_history(put)
    # A tracked-file allowlist excludes personal work trees, caches, old decks, local environments and logs.
    names = git("ls-files","-z").decode().strip("\0").split("\0")
    for name in names:
        p = ROOT/name
        if not (name.startswith(("navlab/","tests/","experiments/","results/frontier_20261224/",
                                "results/cross_20261225/","output/course_final/")) or
                ("/" not in name and p.suffix in (".py", ".md", ".txt")) or name=="LICENSE"):
            continue
        if (name.startswith("output/course_final/raw/") or name == "SUBMISSION.md"
                or p.name in (PDF,MOVIE,"SHA256SUMS.txt","frontier.html","cross.html")):
            continue
        if name.startswith("output/course_final/reproduction/") and p.name not in (
                "source.zip","workbook.mjs","preflight.log","progress.log"):
            continue
        blob = p.read_bytes()
        if name.endswith(".md"):
            s=blob.decode("utf8")
            if name=="README.md":
                s=s.replace("](output/course_final/项目研究报告.pdf)","](../项目研究报告.pdf)")
                s="\n".join(line for line in s.splitlines() if not line.startswith("在制作提交包的 Git 工作区"))+"\n"
            if name=="course_methods.md":
                s=s.replace("](figures/","](output/course_final/figures/")
            if name.startswith("output/course_final/"):
                s=s.replace("](项目研究报告.pdf)","](../../../项目研究报告.pdf)").replace("](演示视频.mp4)","](../../../演示视频.mp4)")
                s=s.replace("reproduction/SOURCES.md","../../SOURCES.md").replace("reproduction/POINT_CLOUD.md","../../POINT_CLOUD.md")
                s=s.replace("把 reproduction 内的六个 course_*.py 和 course_methods.md","把工程根目录的六个原始实验脚本和 course_methods.md")
            blob=s.encode()
        put("project/"+name,blob)
    put("project/REVISION.txt",git("rev-parse","HEAD"))
    put("project/results/cross_20261225/episodes_with_parameters.csv", cross_parameters())
    for name in ("course_check.py", "course_audit.py","course_video.py","course_run.py","course_pdf.py",
                 "course_figures.py","course_report.py","requirements-course.txt", "run.py"):
        require("project/"+name in files,name)
    for name in sorted(files):
        if name.endswith(".zip") or name.endswith(".pptx") or name.endswith(".xlsx"):
            with ZipFile(io.BytesIO(files[name])) as archive:
                require(archive.testzip() is None, name)
    put("SHA256SUMS.txt","".join(f"{digest(v)}  {k}\n" for k,v in sorted(files.items())).encode())
    stage=dest.with_suffix(".building.zip")
    with ZipFile(stage,"w",compression=ZIP_DEFLATED,compresslevel=5) as z:
        for k, v in files.items():
            z.writestr(GROUP+"/"+k,v)
    with ZipFile(stage) as z:
        require(z.testzip() is None and len(z.namelist())==len(files),"Invalid archive")
    stage.replace(dest)
    print(dest,len(files),dest.stat().st_size,digest(dest.read_bytes()))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,default=ROOT,help="Project checkout with the class PPT, individual PDF and patched backend checkouts")
    main(parser.parse_args().assets)
