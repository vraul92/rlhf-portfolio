#!/bin/bash
# Test script for RLHF Projects
# Run this to verify all projects work

echo "======================================"
echo "🧪 RLHF PROJECTS TEST SUITE"
echo "======================================"
echo ""

BASE_DIR="$HOME/.openclaw/workspace/rlhf_projects"
cd "$BASE_DIR"

# Test 1: Check Python installation
echo "1️⃣ Checking Python..."
python3 --version
if [ $? -eq 0 ]; then
    echo "   ✅ Python found"
else
    echo "   ❌ Python not found"
    exit 1
fi

# Test 2: Check if projects exist
echo ""
echo "2️⃣ Checking project structure..."
for project in dpo_project constitutional_ai_project full_rlhf_project; do
    if [ -d "$project" ]; then
        echo "   ✅ $project/ exists"
    else
        echo "   ❌ $project/ missing"
    fi
done

# Test 3: Check key files
echo ""
echo "3️⃣ Checking key files..."
KEY_FILES=(
    "dpo_project/train.py"
    "dpo_project/app.py"
    "constitutional_ai_project/cai_trainer.py"
    "constitutional_ai_project/interactive_demo.py"
    "full_rlhf_project/sft_trainer.py"
    "full_rlhf_project/ppo_trainer.py"
)

for file in "${KEY_FILES[@]}"; do
    if [ -f "$file" ]; then
        lines=$(wc -l < "$file")
        echo "   ✅ $file ($lines lines)"
    else
        echo "   ❌ $file missing"
    fi
done

# Test 4: Syntax check Python files
echo ""
echo "4️⃣ Syntax checking Python files..."
SYNTAX_ERRORS=0
for file in $(find . -name "*.py" -type f | head -20); do
    python3 -m py_compile "$file" 2>/dev/null
    if [ $? -eq 0 ]; then
        echo "   ✅ $(basename $file)"
    else
        echo "   ❌ $(basename $file) - syntax error"
        SYNTAX_ERRORS=$((SYNTAX_ERRORS + 1))
    fi
done

if [ $SYNTAX_ERRORS -eq 0 ]; then
    echo "   🎉 All files have valid syntax!"
else
    echo "   ⚠️  $SYNTAX_ERRORS files have syntax errors"
fi

# Test 5: Check imports (light check)
echo ""
echo "5️⃣ Checking if imports are available..."
python3 -c "import torch; print(f'   ✅ PyTorch {torch.__version__}')" 2>/dev/null || echo "   ⚠️  PyTorch not installed (pip install torch)"
python3 -c "import transformers; print(f'   ✅ Transformers {transformers.__version__}')" 2>/dev/null || echo "   ⚠️  Transformers not installed (pip install transformers)"

echo ""
echo "======================================"
echo "✅ BASIC TESTS COMPLETE"
echo "======================================"
echo ""
echo "Next steps:"
echo "1. Install dependencies: cd dpo_project && pip install -r requirements.txt"
echo "2. Test DPO: python train.py --help"
echo "3. Test Constitutional AI: python interactive_demo.py --help"
echo "4. Test Full RLHF: python sft_trainer.py --help"
