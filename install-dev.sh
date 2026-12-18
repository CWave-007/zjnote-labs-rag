#!/bin/sh
# 源码模式：先装同级目录里的依赖仓（存在才装），再装本仓。
set -e
cd "$(dirname "$0")"
if [ -d "../labs-core" ]; then pip install -e "../labs-core"; fi
if [ -d "../labs-llm" ]; then pip install -e "../labs-llm"; fi
if [ -d "../labs-reading" ]; then pip install -e "../labs-reading"; fi
pip install -e .
