# Tiny stand-in for a SWE-bench image: Python, git, bash and a repo at /testbed with a bug.
FROM python:3.12-alpine
RUN apk add --no-cache git bash
WORKDIR /testbed
RUN printf 'def add(a, b):\n    return a - b\n' > calc.py \
 && git init -q \
 && git -c user.name=t -c user.email=t@t add . \
 && git -c user.name=t -c user.email=t@t commit -qm init
