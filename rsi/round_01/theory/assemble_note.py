"""Assemble theory_note.md from the hand-written parts (out/note_parts/) and the generated Section 3 (out/sec3.md)."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "out", "note_parts")
note = open(os.path.join(HERE, "theory_note_skeleton.md")).read()
sec3 = open(os.path.join(HERE, "out", "sec3.md")).read()
s4, s5, s6, s7, s8 = (open(os.path.join(P, f"sec{i}.md")).read() for i in (4, 5, 6, 7, 8))
s7a, s9 = s7.split("---\n\n## 9. Files")
s9 = "---\n\n## 9. Files" + s9
note = (note.replace("PLACEHOLDER_FALSIFICATION", sec3).replace("PLACEHOLDER_TIGHTENING", s4)
        .replace("PLACEHOLDER_P2", s5).replace("PLACEHOLDER_R02", s6).replace("PLACEHOLDER_END", s7a + s8 + "\n" + s9))
open(os.path.join(HERE, "theory_note.md"), "w").write(note)
print(len(note), "chars")
