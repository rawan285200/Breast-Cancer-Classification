DS1 lab: 09-net-in-pytorch

First time on this laptop? Follow the Laptop setup page on the course site first.

1. Open a terminal in this folder (Windows: Git Bash):   cd ds1-labs/09-net-in-pytorch/code
2. Create and turn on a virtual environment:
     python -m venv .venv
     source .venv/bin/activate        (Windows, Git Bash: source .venv/Scripts/activate)
3. Install what the lab needs:   pip install -r requirements.txt
4. Read LAB_BRIEF.md in this lecture's folder: checkpoints, what to submit, and hints.
     Run the starter: python lab.py. Complete one checkpoint at a time.
     A check of your own with plain assert lines is welcome; no prescribed function names are required.
5. Save your work with Git, not the browser upload. Keep ONE course repository (for example ds1-labs) shared
     with the instructor account aothman-lab, and copy this whole ds1-labs folder into it as it is, so the
     repository has one folder per lab (01-.../code, 04a-classic-models/code, ...) and one per assignment.
     Start the lab on its own branch:   git switch main && git pull && git switch -c lab-09
     Each time a step works:            git add . && git commit -m "09: <what works now>"
     Push, always before you leave:     git push -u origin lab-09   (later: git push)
     When the lab works:                open a pull request lab-09 -> main, merge it, then git switch main && git pull
     Before your final commit, return to the repository root and run: git add 09-net-in-pytorch
     Then git diff --cached --stat: include the report and AI_USE.md as well as the code.
     The .gitignore here keeps caches and the virtual environment out of the repository.
6. AI rule: AI may explain an error or an idea. Your code and your written answers are yours.
     If you used AI, add one line per use to AI_USE.md (what you asked, what you kept). Honest use is fine;
     your instructor may ask you to explain any line you submit.
