import pytest
import torch

from nitorch._models.anatomix import extract_features, AnatomixWeightsError
from nitorch._models.anatomix.unet import AnatomixUNet
from nitorch._models.anatomix.weights import _normalize_download_url

ARCH = dict(num_downs=2, ngf=4, output_nc=8)


@pytest.fixture
def fake_checkpoint(tmp_path):
    """A synthetic anatomix checkpoint: a small model's own state_dict."""
    model = AnatomixUNet(input_nc=1, **ARCH)
    path = tmp_path / 'fake_anatomix.pth'
    torch.save(model.state_dict(), path)
    return str(path)


def test_extract_features_shape_and_device(fake_checkpoint):
    volume = torch.rand(1, 1, 16, 16, 16)
    features = extract_features(volume, weights_path=fake_checkpoint, **ARCH)
    assert features.shape == (1, ARCH['output_nc'], 16, 16, 16)
    assert features.device == volume.device


def test_extract_features_standalone_no_registration_objects(fake_checkpoint):
    # (*spatial,) input, no batch/channel dims, no registration workflow involved
    volume = torch.rand(16, 16, 16)
    features = extract_features(volume, weights_path=fake_checkpoint, **ARCH)
    assert features.shape == (1, ARCH['output_nc'], 16, 16, 16)


def test_extract_features_indivisible_spatial_shape_raises_clear_error(fake_checkpoint):
    # num_downs=2 requires spatial dims divisible by 4; 15 is not
    volume = torch.rand(1, 1, 15, 16, 16)
    with pytest.raises(ValueError, match='divisible'):
        extract_features(volume, weights_path=fake_checkpoint, **ARCH)


def test_extract_features_missing_weights_raises_descriptive_error():
    volume = torch.rand(1, 1, 16, 16, 16)
    with pytest.raises(AnatomixWeightsError, match='weights_path'):
        extract_features(volume)


def test_extract_features_bad_path_raises_descriptive_error(tmp_path):
    volume = torch.rand(1, 1, 16, 16, 16)
    bad_path = str(tmp_path / 'does_not_exist.pth')
    with pytest.raises(AnatomixWeightsError, match='does not exist'):
        extract_features(volume, weights_path=bad_path)


def test_normalize_download_url_converts_real_huggingface_blob_url():
    blob = 'https://huggingface.co/neeldey/anatomix/blob/main/anatomix%2Bbrains.pth'
    resolve = 'https://huggingface.co/neeldey/anatomix/resolve/main/anatomix%2Bbrains.pth'
    assert _normalize_download_url(blob) == resolve
    # a www. subdomain is also a legitimate huggingface.co host
    www_blob = 'https://www.huggingface.co/neeldey/anatomix/blob/main/x.pth'
    assert _normalize_download_url(www_blob).startswith(
        'https://www.huggingface.co/neeldey/anatomix/resolve/main/')


@pytest.mark.parametrize('url', [
    # a non-huggingface host containing '/blob/' (its own, legitimate URL
    # shape, e.g. GitHub) must never be rewritten
    'https://github.com/someorg/somerepo/blob/main/file.pth',
    # lookalike/adversarial hosts: 'huggingface.co' as a substring of the
    # *host* or *path*, but not the actual huggingface.co host
    'https://huggingface.co.evil.com/blob/main/file.pth',
    'https://not-huggingface.co/blob/main/file.pth',
    'https://example.com/huggingface.co/blob/main/file.pth',
    'https://evil.com/huggingface.co/blob/main/file.pth',
])
def test_normalize_download_url_does_not_rewrite_other_hosts(url):
    assert _normalize_download_url(url) == url
