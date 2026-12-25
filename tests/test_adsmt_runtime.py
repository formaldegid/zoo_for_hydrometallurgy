from pathlib import Path
import pytest
from app.adsmt_runtime import (
    AdsMTRuntime, AdsMTRuntimeError, detect_adsmt_mode,
    DATASETS, ENCODERS, PRETRAIN_ENCODERS,
)


def make_repo(tmp_path):
    (tmp_path / 'main.py').write_text('# AdsMT entrypoint')
    (tmp_path / 'configs' / 'Alloy-GMAE').mkdir(parents=True)
    (tmp_path / 'configs' / 'Alloy-GMAE' / 'schnet.yml').write_text('')
    (tmp_path / 'configs' / 'Alloy-GMAE' / 'finetune').mkdir()
    (tmp_path / 'configs' / 'Alloy-GMAE' / 'finetune' / 'gemnet-oc.yml').write_text('')
    (tmp_path / 'configs' / 'pretrain' / 'base').mkdir(parents=True)
    (tmp_path / 'configs' / 'pretrain' / 'base' / 'gemnet-oc.yml').write_text('')
    (tmp_path / 'scripts').mkdir()
    return tmp_path


def test_platform_detection():
    assert detect_adsmt_mode('nt', 'win32') == 'wsl'
    assert detect_adsmt_mode('posix', 'linux') == 'linux'
    with pytest.raises(AdsMTRuntimeError):
        detect_adsmt_mode('posix', 'darwin')


def test_auto_mode_uses_linux_on_linux(tmp_path):
    repo = make_repo(tmp_path)
    runtime = AdsMTRuntime(str(repo), mode='linux')
    assert runtime.mode == 'linux'
    assert runtime.platform_label.startswith('Linux')


def test_linux_runtime_validates_upstream_checkout(tmp_path):
    repo = make_repo(tmp_path)
    runtime = AdsMTRuntime(str(repo), mode='linux')
    command = runtime.train_command('Alloy-GMAE', 'schnet')
    assert command[:2] == ['bash', '-lc']
    assert 'configs/Alloy-GMAE/schnet.yml' in command[2]
    assert '--runs' in command[2] and '1' in command[2]
    assert 'conda run --no-capture-output' in command[2]


def test_unknown_encoder_rejected(tmp_path):
    repo = make_repo(tmp_path)
    runtime = AdsMTRuntime(str(repo), mode='linux')
    with pytest.raises(AdsMTRuntimeError):
        runtime.train_command('Alloy-GMAE', 'unknown')


def test_unknown_dataset_rejected(tmp_path):
    repo = make_repo(tmp_path)
    runtime = AdsMTRuntime(str(repo), mode='linux')
    with pytest.raises(AdsMTRuntimeError):
        runtime.train_command('OC20-LMAE', 'schnet')


def test_missing_repo_rejected(tmp_path):
    with pytest.raises(AdsMTRuntimeError):
        AdsMTRuntime(str(tmp_path / 'missing'), mode='linux')


def test_wsl_command_accepts_linux_and_windows_paths():
    runtime = AdsMTRuntime('/home/test/AdsMT', mode='wsl')
    cmd = runtime.train_command('FG-GMAE', 'cgcnn')
    assert cmd[0] == 'wsl.exe'
    assert cmd[-1].startswith('export LANG=C.UTF-8 LC_ALL=C.UTF-8; ')
    assert 'wslpath -a' in cmd[-1]
    assert 'configs/FG-GMAE/cgcnn.yml' in cmd[-1]


def test_wsl_accepts_a_windows_repo_path():
    runtime = AdsMTRuntime(r'C:\Users\Researcher\AdsMT', mode='wsl')
    cmd = runtime.download_command()
    assert 'C:\\Users\\Researcher\\AdsMT' in cmd[-1]
    assert 'wslpath -a' in cmd[-1]


def test_pretraining_encoder_allowlist(tmp_path):
    repo = make_repo(tmp_path)
    runtime = AdsMTRuntime(str(repo), mode='linux')
    with pytest.raises(AdsMTRuntimeError):
        runtime.pretrain_command('schnet')
    script = runtime.pretrain_command('gemnet-oc')[2]
    assert '--mode pretrain' in script
    assert 'configs/pretrain/base/gemnet-oc.yml' in script
    assert 'conda run --no-capture-output' in script


def test_environment_setup_prefers_mamba_when_available(tmp_path):
    repo = make_repo(tmp_path)
    (repo / 'env.yml').write_text('name: adsmt')
    runtime = AdsMTRuntime(str(repo), mode='linux')
    script = runtime.environment_setup_command()[2]
    assert 'env.yml' in script
    assert 'mamba env create' in script
    assert 'conda env create' in script


def test_finetune_builds_config_override_and_checks_checkpoint(tmp_path):
    repo = make_repo(tmp_path)
    runtime = AdsMTRuntime(str(repo), mode='linux')
    command = runtime.finetune_command('Alloy-GMAE', 'gemnet-oc', '/home/user/checkpoint.pt')
    assert 'configs/Alloy-GMAE/finetune/gemnet-oc.yml' in command[2]
    assert 'ckpt_path' in command[2]
    assert '/home/user/checkpoint.pt' in command[2]
    assert 'test -f "$checkpoint"' in command[2]
    with pytest.raises(AdsMTRuntimeError):
        runtime.finetune_command('Alloy-GMAE', 'schnet', '/tmp/model.pt')
    with pytest.raises(AdsMTRuntimeError):
        runtime.finetune_command('Alloy-GMAE', 'gemnet-oc', '  ')


def test_wsl_finetune_converts_windows_checkpoint_path():
    runtime = AdsMTRuntime('/home/user/AdsMT', mode='wsl')
    command = runtime.finetune_command('Alloy-GMAE', 'gemnet-oc', r'C:\models\checkpoint.pt')
    assert 'wslpath -a' in command[-1]
    assert 'C:\\models\\checkpoint.pt' in command[-1]


def test_attention_command_builds_upstream_arguments(tmp_path):
    repo = make_repo(tmp_path)
    runtime = AdsMTRuntime(str(repo), mode='linux')
    command = runtime.attention_command('configs/Alloy-GMAE/schnet.yml', '/tmp/adsmt.pt')
    script = command[2]
    assert '--mode attn4sites' in script
    assert '--config-yml configs/Alloy-GMAE/schnet.yml' in script
    assert '--checkpoint "$checkpoint"' in script
    assert 'exp_results/attn4sites/attn4site.log' in script
