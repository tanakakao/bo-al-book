"""Number the mathematical statements once for print, web and notebooks."""
from collections import Counter
from pathlib import Path
import re

labels = dict(D="定義", A="仮定", T="定理", L="補題", P="命題", C="系",
              R="注意", G="算法")
indexed = "DTLPC"


def read_theory():
    source = Path(__file__).with_name("theory.txt").read_text(encoding="utf8")
    for chapter in re.split("(?m)^@", source)[1:]:
        heading, *lines, problem, answer = chapter.strip().splitlines()
        n, title = heading.split(" ", 1)
        assert problem.startswith("Q|") and answer.startswith("S|")
        count, nodes, entries = Counter(), [], []
        for line in lines:
            assert line.count("$") % 2 == 0, (n, line)
            if line.startswith("## "):
                nodes.append(("h", line[3:]))
            elif line.startswith("$$"):
                assert line.endswith("$$")
                nodes.append(("eq", line[2:-2]))
            elif line.startswith("F|"):
                assert next(x for x in reversed(nodes) if x[0] != "eq")[1][0] in "定命補"
                nodes.append(("proof", line[2:]))
                count["F"] += 1
            elif line[1:2] == "|":
                tag, topic, body = line.split("|", 2)
                count[tag] += 1
                number = f"{int(n)}.{count[tag]}"
                name = labels[tag] + " " + number + "　" + topic
                anchor = f"th-{n}-{tag}{count[tag]}"
                nodes.append(("block", name, body, anchor))
                if tag in indexed:
                    entries.append(("entry", name, n, anchor))
            else:
                nodes.append(("p", line))
        assert count["D"] and count["A"] and count["F"]
        assert count["F"] == sum(count[t] for t in "TPL")
        yield n, (title, nodes, entries, problem[2:], answer[2:], chapter)


theory = dict(read_theory())
assert list(theory) == [f"{i:02}" for i in range(1,37)]


def markdown(nodes):
    for kind, text, *args in nodes:
        if kind == "h":
            yield "## " + text
        elif kind == "eq":
            yield "$$" + text + "$$"
        elif kind == "block":
            yield "**" + text + "**　" + args[0]
        elif kind == "proof":
            yield "**証明**　" + text
        else:
            yield text
