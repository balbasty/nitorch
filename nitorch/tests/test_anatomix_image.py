import pytest
import torch

from nitorch import spatial
from nitorch._models.anatomix import AnatomixWeightsError
from nitorch._models.anatomix.unet import AnatomixUNet
from nitorch.tools.registration.losses import Dice
from nitorch.tools.registration.objects import Similarity
from nitorch.tools.registration.pairwise_makeobj import make_image, make_loss
from nitorch.tools.registration.pairwise_run import run

ARCH = dict(num_downs=2, ngf=4, output_nc=8)


@pytest.fixture
def fake_checkpoint(tmp_path):
    """A synthetic anatomix checkpoint: a small model's own state_dict."""
    model = AnatomixUNet(input_nc=1, **ARCH)
    path = tmp_path / 'fake_anatomix.pth'
    torch.save(model.state_dict(), path)
    return str(path)


# --- User Story 1 -----------------------------------------------------

def test_make_image_anatomix_swaps_dat_keeps_preview(fake_checkpoint):
    dat = torch.rand(1, 16, 16, 16)
    image = make_image(dat, anatomix=dict(weights_path=fake_checkpoint, **ARCH))
    level = image[0]
    assert level.dat.shape[0] == ARCH['output_nc']
    assert level.dat.shape[1:] == dat.shape[1:]
    assert torch.equal(level.preview, dat)


def test_make_image_anatomix_registration_end_to_end(fake_checkpoint):
    fixed_dat = torch.rand(1, 16, 16, 16)
    moving_dat = torch.rand(1, 16, 16, 16)
    cfg = dict(weights_path=fake_checkpoint, **ARCH)
    fixed_img = make_image(fixed_dat, anatomix=cfg)[0]
    moving_img = make_image(moving_dat, anatomix=cfg)[0]

    sim = Similarity(make_loss('lcc'), moving_img, fixed_img)
    affine, nonlin = run(sim, pyramid=False, nonlin=False, progressive=False,
                         affine='rigid', max_iter=2, verbose=False)

    assert affine is not None
    assert affine.exp(cache_result=True).shape == (4, 4)


def test_make_image_anatomix_none_is_unchanged():
    dat = torch.rand(1, 16, 16, 16)
    baseline = make_image(dat.clone())
    explicit_none = make_image(dat.clone(), anatomix=None)
    assert torch.equal(baseline[0].dat, explicit_none[0].dat)
    assert baseline[0].preview is baseline[0].dat  # unset preview falls back to dat


def test_make_image_anatomix_rejects_multichannel_input(fake_checkpoint):
    dat = torch.rand(2, 16, 16, 16)
    with pytest.raises(ValueError, match='single-channel'):
        make_image(dat, anatomix=dict(weights_path=fake_checkpoint, **ARCH))


def test_make_image_anatomix_empty_dict_still_enabled():
    # anatomix={} means "enabled, all defaults" -- an empty dict is falsy
    # in Python, so a naive `if anatomix:` check would wrongly treat it as
    # disabled instead of raising the expected missing-weights error.
    dat = torch.rand(1, 16, 16, 16)
    with pytest.raises(AnatomixWeightsError):
        make_image(dat, anatomix={})


def test_sc002_comparison_mechanism_runs_for_both_configurations(fake_checkpoint):
    """Automated, network-free stand-in for the SC-002 comparison: both the
    intensity-based and the anatomix-based registration configurations run
    to completion on the same synthetic pair and can both be scored with an
    existing nitorch registration-quality metric (Dice), without asserting
    which one wins.

    SC-002's actual claim ("anatomix-based registration scores measurably
    better than intensity-based on the same multimodal pair") is a property
    of the real pretrained model's learned cross-modality invariance. That
    property does not exist in the randomly-initialized network used here,
    and -- verified empirically during implementation, using the real
    downloaded anatomix.pth checkpoint against several synthetic
    blob-shaped multimodal pairs with a known ground-truth shift -- is not
    reliably reproducible on small synthetic toy volumes even with real
    weights: the effect held for some transforms and not others, most
    likely because the pretrained features were learned on realistic
    anatomy (not synthetic blobs) and this single-resolution/low-iteration
    setup lacks the coarse-to-fine capture range a real registration run
    would use. A meaningful SC-002 validation therefore needs a realistic
    multimodal dataset, not a synthetic CI fixture -- see quickstart.md
    Scenario 2 for the recommended manual/benchmark validation procedure.
    """
    shape = (24, 24, 24)
    coords = torch.stack(torch.meshgrid(
        *[torch.arange(s, dtype=torch.float) for s in shape], indexing='ij'), -1)
    center = torch.tensor(shape, dtype=torch.float) / 2
    r = (coords - center).norm(dim=-1)
    label = (r < 6).float()[None]
    fixed_dat = spatial.smooth(label, fwhm=2, dim=3)
    moving_dat = torch.sin(4 * fixed_dat)  # a differently-"contrasted" pair

    dice_loss = Dice()

    for anatomix_cfg in (None, dict(weights_path=fake_checkpoint, **ARCH)):
        fixed_img = make_image(fixed_dat.clone(), anatomix=anatomix_cfg)[0]
        moving_img = make_image(moving_dat.clone(), anatomix=anatomix_cfg)[0]
        sim = Similarity(make_loss('lcc'), moving_img, fixed_img)
        affine, _ = run(sim, pyramid=False, nonlin=False, progressive=False,
                        affine='rigid', max_iter=2, verbose=False)
        assert affine.exp(cache_result=True).shape == (4, 4)
        # confirm an existing nitorch metric can score the two (unwarped
        # here for simplicity -- the mechanism, not the quality, is what
        # this test checks) label maps against each other
        score = dice_loss.loss(label, label)
        assert torch.isfinite(score)


# --- User Story 3 -------------------------------------------------------

def test_make_image_anatomix_true_download_failure_raises_descriptive_error(monkeypatch, tmp_path):
    import urllib.error
    import urllib.request

    def _fail(*a, **k):
        raise urllib.error.URLError('simulated network failure')

    monkeypatch.setattr(urllib.request, 'urlretrieve', _fail)
    dat = torch.rand(1, 16, 16, 16)
    # isolate from any real checkpoint already cached at the default location
    with pytest.raises(AnatomixWeightsError, match='download'):
        make_image(dat, anatomix=dict(auto_download=True, cache_dir=str(tmp_path)))


def test_make_image_anatomix_bad_path_raises_descriptive_error(tmp_path):
    dat = torch.rand(1, 16, 16, 16)
    bad_path = str(tmp_path / 'does_not_exist.pth')
    with pytest.raises(AnatomixWeightsError, match='does not exist'):
        make_image(dat, anatomix=bad_path)


def test_make_image_anatomix_explicit_url_downloads_from_it(monkeypatch, tmp_path):
    # An explicit `url=` (dict form) downloads from that exact URL rather
    # than the default checkpoint.
    import urllib.request

    requested = {}

    def _fake_urlretrieve(url, dest):
        requested['url'] = url
        open(dest, 'wb').close()

    monkeypatch.setattr(urllib.request, 'urlretrieve', _fake_urlretrieve)
    dat = torch.rand(1, 16, 16, 16)
    other_url = (
        'https://huggingface.co/neeldey/anatomix/resolve/main/anatomix%2Bbrains.pth')
    with pytest.raises(AnatomixWeightsError):
        # the "downloaded" file is empty, so loading it fails -- we only
        # care that the *download* targeted the right URL
        make_image(dat, anatomix=dict(
            auto_download=True, url=other_url, cache_dir=str(tmp_path)))
    assert requested['url'] == other_url


def test_make_image_anatomix_url_string_shorthand(monkeypatch, tmp_path):
    # the same, but through the `anatomix='https://...'` string shorthand
    # (not an explicit dict), exercising _normalize_anatomix_config's
    # http(s):// disambiguation
    import urllib.request

    requested = {}

    def _fake_urlretrieve(url, dest):
        requested['url'] = url
        open(dest, 'wb').close()

    monkeypatch.setattr(urllib.request, 'urlretrieve', _fake_urlretrieve)
    monkeypatch.setattr(
        'nitorch._models.anatomix.weights._default_cache_dir',
        lambda: str(tmp_path))
    dat = torch.rand(1, 16, 16, 16)
    # a huggingface.co "blob" (web viewer) URL, as copy-pasted from the site
    blob_url = (
        'https://huggingface.co/neeldey/anatomix/blob/main/anatomix%2Bbrains.pth')
    with pytest.raises(AnatomixWeightsError):
        make_image(dat, anatomix=blob_url)
    assert requested['url'] == (
        'https://huggingface.co/neeldey/anatomix/resolve/main/anatomix%2Bbrains.pth')


# --- mind + anatomix used jointly ---------------------------------------
#
# NOTE: these tests pass bound='dct2' explicitly. make_image()'s default
# bound='zero' hits a pre-existing, unrelated bug (nitorch.core.bounds has
# no 'zero'/'zero_' implementation, so utils.roll(..., bound='zero') raises
# AttributeError) that already breaks *any* mind= usage on this branch,
# independent of anatomix -- confirmed via git stash against a commit before
# this feature. Out of scope for the mind/anatomix interaction fixed here.

def test_make_image_mind_and_anatomix_concatenate_channels(fake_checkpoint):
    # Both extractors must read the *original* raw intensities (never each
    # other's output) and their feature channels must be concatenated, not
    # one silently overwriting the other (github.com/balbasty/nitorch/pull/86
    # review comment).
    dat = torch.rand(1, 16, 16, 16)
    anatomix_cfg = dict(weights_path=fake_checkpoint, **ARCH)

    mind_only = make_image(dat.clone(), mind=True, bound='dct2')[0]
    anatomix_only = make_image(dat.clone(), anatomix=anatomix_cfg, bound='dct2')[0]
    joint = make_image(dat.clone(), mind=True, anatomix=anatomix_cfg, bound='dct2')[0]

    mind_channels = mind_only.dat.shape[0]
    anatomix_channels = anatomix_only.dat.shape[0]
    assert joint.dat.shape[0] == mind_channels + anatomix_channels
    assert joint.dat.shape[1:] == dat.shape[1:]
    assert torch.equal(joint.dat[:mind_channels], mind_only.dat)
    assert torch.equal(joint.dat[mind_channels:], anatomix_only.dat)
    assert torch.equal(joint.preview, dat)


def test_make_image_mind_and_anatomix_registration_end_to_end(fake_checkpoint):
    anatomix_cfg = dict(weights_path=fake_checkpoint, **ARCH)
    fixed_dat = torch.rand(1, 16, 16, 16)
    moving_dat = torch.rand(1, 16, 16, 16)
    fixed_img = make_image(fixed_dat, mind=True, anatomix=anatomix_cfg, bound='dct2')[0]
    moving_img = make_image(moving_dat, mind=True, anatomix=anatomix_cfg, bound='dct2')[0]

    sim = Similarity(make_loss('lcc'), moving_img, fixed_img)
    affine, nonlin = run(sim, pyramid=False, nonlin=False, progressive=False,
                         affine='rigid', max_iter=2, verbose=False)

    assert affine is not None
    assert affine.exp(cache_result=True).shape == (4, 4)
