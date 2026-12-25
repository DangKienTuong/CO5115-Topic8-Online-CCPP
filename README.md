# CO5115 Advanced Algorithms, Topic 8 Final Submission

Topic 8: Online Complete Coverage Path Planning in Unknown Environments

This directory contains the integrated submission package combining BA\* (with BCD-BFS comparison baseline), simplified ε\*, C\* using Rapidly Covering Graphs (RCG), and an adapted Grid Reinforcement Learning agent (multi-scale SGCNN with masked PPO). All original member directories (`BA star/`, `C star/`, `repsilon_rll/`) remain unmodified outside this folder.

## Team Members and Responsibilities

The team collaborated without a designated team leader and without numerical contribution percentages. Ownership across code, report sections, and video segments is listed below.

- Đặng Minh Quân (2670358): BA\* and BCD-BFS implementation (`code/src/ccpp/bastar.py`, `code/notebooks/Advance_Algorithm_BAStar.ipynb`), MST lower bound, BA\* scaling and BCD-BFS comparison, corresponding report sections, and video Part 1 (approximately 6m 31s).
- Đặng Kiến Tường (2670391): C\* RCG implementation (`code/src/ccpp/cstar.py`, `code/notebooks/Advance_Algorithm_CStar.ipynb`), C\* unit tests, RCG/Euler audit, sensitivity and ablations, plus unified repository consolidation, parity verification, Held-Karp exact optimality extension, four-way comparative report integration, unified figures and tables, and video Part 2 (approximately 6m 24s).
- Nguyễn Minh Bảo Ân (2670248): Simplified ε\* (`code/src/ccpp/epsilon_star.py`, `code/notebooks/Epsilon_Star_CCPP.ipynb`) and Grid RL (`code/src/ccpp/rl_ccpp/`, `code/notebooks/RL_CCPP_Notebook.ipynb`), PPO training, 30-rollout stochastic evaluation, five-layout adversarial stress test, `escape_steps=1` hybrid diagnostic, corresponding report sections, and video Part 3 (approximately 5m 59s).

## Deliverables

- `CO5115_Topic8_Final_Report.pdf`: Compiled 24-page LaTeX report covering taxonomy, problem formulation, complexity, algorithms, correctness proofs, unified four-way benchmark evaluation, ablations, Held-Karp exact optimality gaps, adversarial tests, RL training and stochastic evaluation, extensions, limitations, references, and appendices.
- `CO5115_Topic8_Presentation.mp4`: Merged 19-minute 1080p presentation video (30 fps H.264, 48 kHz stereo AAC) with section title cards naming each presenter, 1.38x pitch-preserved playback, and two-pass EBU R128 loudness normalization (including pre-amplification of Part 3 so all three spoken parts are balanced and clearly audible).
- `code/`: Unified Python package, original executed notebooks, canonical frozen data artifacts, unit tests, and reproducible scripts.
- `report/`: LaTeX source (`final_report.tex`, `tables_main.tex`, `table_appendix_per_map.tex`) and vector PDF figures (`figures/`).

## Directory Structure

```text
G_03_Topic8_Final_Submission/
  CO5115_Topic8_Final_Report.pdf
  CO5115_Topic8_Presentation.mp4
  README.md
  code/
    requirements.txt
    src/ccpp/
      __init__.py
      environment.py
      bastar.py
      cstar.py
      epsilon_star.py
      analysis.py
      rl_ccpp/
        __init__.py
        env_wrapper.py
        models.py
        agent.py
        train.py
        benchmark.py
        validate.py
        colab_utils.py
    notebooks/
      Advance_Algorithm_BAStar.ipynb
      Advance_Algorithm_CStar.ipynb
      Epsilon_Star_CCPP.ipynb
      RL_CCPP_Notebook.ipynb
    data/
      cstar_results.json
      unified_summary.json
      rl_ccpp_artifact/
        checkpoints/
        logs/
        results/
    tests/
      test_all_algorithms.py
    scripts/
      run_unified_analysis.py
      generate_report_figures.py
      generate_report_tables.py
      build_presentation_video.py
  report/
    final_report.tex
    tables_main.tex
    table_appendix_per_map.tex
    figures/
```

## Requirements

Tested on Windows 11 with Python 3.12.10, MiKTeX (`xelatex`), and FFmpeg (with `libx264` and `aac`). Install Python dependencies from `code/`:

```powershell
pip install -r code/requirements.txt
```

PyTorch (`torch>=2.1`) is optional and required only for executing RL checkpoint inference or retraining PPO policies. All non-PyTorch modules, tests, figures, and tables run without PyTorch.

## Reproducing All Results

Run from `G_03_Topic8_Final_Submission/`:

```powershell
# 1. Run unified unit tests (16 executed checks, 1 torch-only check skipped without PyTorch)
python -m unittest discover -s code/tests -v

# 2. Verify exact parity against canonical 4-way CSVs, run BCD-BFS, and compute Held-Karp DP optima
python -u code/scripts/run_unified_analysis.py

# 3. Regenerate unified vector PDF figures and PNG previews
python -u code/scripts/generate_report_figures.py

# 4. Regenerate auto-synced LaTeX tables
python -u code/scripts/generate_report_tables.py

# 5. Recompile the PDF report (run twice for references)
Set-Location report
xelatex -interaction=nonstopmode final_report.tex
xelatex -interaction=nonstopmode final_report.tex
Copy-Item final_report.pdf ..\CO5115_Topic8_Final_Report.pdf -Force
Set-Location ..

# 6. Rebuild the merged presentation video (reads member videos from parent directory)
python -u code/scripts/build_presentation_video.py
```

## Notes on Timing Provenance and Scope

- Route metrics for BA\*, C\*, and simplified ε\* are deterministic and reproduced with zero numerical error across all 25 benchmark maps at both `r=2` and `r=5`.
- Master table step timings for BA\*, C\*, and simplified ε\* come from the 23 December 2026 local CPU refresh (Linux, Intel Core i5-6200U). C\* standalone sweep timings come from Windows 11 (Intel Core i5-13500H). Pure RL deterministic timings and training logs come from Kaggle (Tesla T4 GPU).
- Pure RL deterministic runs hit the 100,000-step cap on all 25 maps (0/25 completions); its path, turn, and step-time values reflect incomplete capped trajectories rather than completed routes.
- Simplified ε\* is a cell-based grid adaptation inspired by Song and Gupta (2018), not a reproduction of their continuous ETM/MAPS planner. The published competitive ratio of 2 by Gabriely and Rimon (2003) applies to Spiral-STC and Scan-STC under their square-tool model, not to the planners implemented here.
