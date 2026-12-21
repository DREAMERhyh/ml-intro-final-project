"""按课程要求打包电子版代码和 PDF 报告。"""

import argparse
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

README = """# 多模态会话情感分析

中国科学院大学《机器学习导论》2026 年秋季课程大作业。模型和分工见同一附件中的 PDF 报告。

## 获取数据与运行

登录 [CCF BDCI 训练赛 981](https://www.datafountain.cn/competitions/981)，在赛题「数据」页获取数据。将 `train_ids.csv`、`test_ids.csv`、`text_features.pkl`、`audio_features.pkl`、`visual_features.pkl`、`IDs.pkl`、`train_label.pkl`、`Speakers.pkl` 放在本目录下的 `data/`。

从本目录运行。仅核验已有预测时，安装 numpy、pandas、scikit-learn 即可，无需 GPU。训练各模块前请另存一份副本，避免覆盖已交付的预测。建议使用 Python 3.12。完整配置与复现环境见 [最终方案说明](code/ensemble/README.md)，各模型复现命令在各自代码子目录的 README 中。

```bash
python -m pip install -r requirements.txt
python code/ensemble/finalize.py --verify
```

`split.npz` 固定对话级训练/验证划分。`predictions/submission.csv` 是赛题格式的最终预测。`experiments/final_results.json` 和 `experiments/ensemble_grouped.json` 记录验证结果。重新运行 `python code/ensemble/make_demo.py` 可生成离线验证样例演示。

## 全量五折与视觉配对

补充实验的环境、图表和复算入口见 [报告复现说明](report/review/README.md)。汇总结果为 `report/review/replication.json`。源稿直接编译不含学号。补充实验的逐句缓存需在本地重新生成。

## AI 工具及使用范围

小组成员自主选题、调研并确定总体研究方向。后续使用 OpenAI Codex 等 AI 工具生成具体实现代码，协助修正部分研究思路、调试程序、复核实验结果并制作报告、幻灯片和讲稿。文中数值来自实际运行记录和预测文件复算。
"""


def code_files():
    for name in ("requirements.txt", "split.npz", "eval_weight_f1.py"):
        yield ROOT / name
    for name in ("README.md", "main.tex", "architecture.tex", "plots.py", "replicate.py",
                 "audit.py", "replication.json", "data.pdf", "context.pdf", "ablation.pdf",
                 "folds.pdf", "errors.pdf"):
        yield ROOT / "report" / "review" / name
    for file in sorted((ROOT / "code").rglob("*")):
        if file.is_file() and (file.suffix in (".py", ".md", ".json") or file.name.startswith("requirements")):
            yield file
    for directory, allowed in (("experiments", (".md", ".json")), ("predictions", (".csv",)), ("figures", (".png",))):
        for file in sorted((ROOT / directory).iterdir()):
            if file.is_file() and file.suffix in allowed:
                yield file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", type=int, help="报名组号，定号前可省略")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--course-report", type=Path, help="本地实名 PDF，省略时使用不含学号的公开版")
    parser.add_argument("--with-ppt", action="store_true", help="按第 3 章课件格式附加课堂展示")
    args = parser.parse_args()
    if args.group is not None and args.group < 1:
        parser.error("组号必须是正整数")

    label = f"{args.group}组" if args.group else "多模态会话情感分析"
    stem = f"2026大作业-{label}-黄奕皓"
    output = args.output_dir.resolve() / f"{stem}.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    code = f"{stem}/{label}-code"

    # 教师附件保留复现所需的概率和 ID，验证标签由下载的数据重新读取。
    with np.load(ROOT / "code/fusion/fusion_seeds_val_probs.npz") as source:
        archive = io.BytesIO()
        np.savez_compressed(archive, **{key: source[key] for key in ("va", "te", "ids_va", "ids_te")})

    files = list(code_files())
    report = args.course_report or ROOT / "report/大作业报告.pdf"
    if not report.is_file() or any(file.stat().st_size > 100_000_000 for file in files):
        raise ValueError("PDF 报告缺失，或待打包文件超过 100 MB")
    working = output.with_suffix(".zip.part")
    with ZipFile(working, "w", compression=ZIP_DEFLATED, compresslevel=8) as package:
        package.write(report, f"{stem}/{label}-报告.pdf")
        if args.with_ppt:
            package.write(ROOT / "report/课堂展示.pptx", f"{stem}/{label}-展示.pptx")
            package.write(ROOT / "report/逐页汇报讲稿.md", f"{stem}/逐页汇报讲稿.md")
        package.writestr(f"{code}/README.md", README)
        package.writestr(f"{code}/code/fusion/fusion_seeds_val_probs.npz", archive.getvalue())
        for file in files:
            package.write(file, f"{code}/{file.relative_to(ROOT).as_posix()}")

    with ZipFile(working) as package:
        if package.testzip() is not None:
            raise ValueError("ZIP 校验失败")
        names = package.namelist()
        if len(names) != len(set(names)):
            raise ValueError("ZIP 包含重复文件")
    working.replace(output)
    print(f"{output}（{len(names)} 个文件，{output.stat().st_size:,} 字节）")


if __name__ == "__main__":
    main()
