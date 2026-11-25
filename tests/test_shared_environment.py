import os
from pathlib import Path
import shlex
import subprocess

SCRIPT=Path(__file__).resolve().parents[1]/'scripts/use_shared_environment.sh'


def test_shared_activation_reuses_environment_and_does_not_install(tmp_path):
    root=tmp_path/'shared root'
    binary=root/'envs/roof-segmentation/bin';binary.mkdir(parents=True)
    python=binary/'python';python.write_text('#!/bin/sh\nexit 99\n');python.chmod(0o755)
    (binary/'activate').write_text('export VIRTUAL_ENV='+shlex.quote(str(binary.parent))+'\n')
    checkpoint=root/'models/sam_vit_b_01ec64.pth';checkpoint.parent.mkdir();checkpoint.touch()
    result=subprocess.run(['bash','-c',
        'source "$1" "$2" || exit; printf "ROOT=%s\\nENV=%s\\nLABELS=%s\\nSAM=%s\\nTMP=%s\\n" "$ROOF_TOOL_ROOT" "$VIRTUAL_ENV" "$ROOF_ANNOTATION_ROOT" "$ROOF_SAM_CHECKPOINT" "$TMPDIR"',
        'bash',str(SCRIPT),str(root)],text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    assert f'ROOT={root}' in result.stdout
    assert f'ENV={binary.parent}' in result.stdout
    assert f'LABELS={root}/manual_annotations' in result.stdout
    assert f'SAM={checkpoint}' in result.stdout
    assert f'TMP={root}/tmp-' in result.stdout
    assert not (root/'manual_annotations').exists()


def test_shared_activation_requires_readable_environment(tmp_path):
    result=subprocess.run(['bash','-c','source "$1" "$2"','bash',str(SCRIPT),str(tmp_path)],text=True,capture_output=True)
    assert result.returncode!=0
    assert 'missing or inaccessible' in result.stderr
