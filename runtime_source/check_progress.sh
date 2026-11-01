#!/bin/bash
cd /data2/ylhan2026/09_Benchmark_EEGDenoise
echo "=== EEG Dataset Download Progress ==="
echo "Time: $(date)"
echo ""

for task in erp sleep epilepsy; do
    case $task in
        erp) dir="data/erp/erpbci"; total=245;;
        sleep) dir="data/sleep/sleep-edfx"; total=394;;
        epilepsy) dir="data/epilepsy/chbmit"; total=686;;
    esac
    
    edf=$(find "$dir" -name "*.edf" -not -name "*.tmp" 2>/dev/null | wc -l)
    tmp=$(find "$dir" -name "*.tmp" 2>/dev/null | wc -l)
    done=$((edf + tmp))
    pct=$((done * 100 / total))
    size=$(du -sh "$dir" 2>/dev/null | cut -f1)
    
    bar=""
    for i in $(seq 1 $((pct / 5))); do bar="${bar}#"; done
    for i in $(seq $((pct / 5 + 1)) 20); do bar="${bar}-"; done
    
    printf "%-12s [%s] %3d%% (%d/%d) %s\n" "${task}:" "${bar}" "${pct}" "${done}" "${total}" "${size}"
    echo "          Done: ${edf} EDFs | Active: ${tmp} tmp files"
    echo ""
done

echo "Motor Imagery: BCIC 2a (9 subjects) -- already complete"
echo ""
echo "Total data size: $(du -sh data/ 2>/dev/null | cut -f1)"
