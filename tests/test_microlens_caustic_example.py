import importlib.util
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import pytest


EXAMPLE_PATH = Path(__file__).parents[1] / "examples" / "microlens_caustic.py"
SPEC = importlib.util.spec_from_file_location("microlens_caustic", EXAMPLE_PATH)
microlens_caustic = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(microlens_caustic)


TRUNCATION_PATH = EXAMPLE_PATH.with_name("plot_truncation_mass.py")
TRUNCATION_SPEC = importlib.util.spec_from_file_location("plot_truncation_mass", TRUNCATION_PATH)
truncation_mass = importlib.util.module_from_spec(TRUNCATION_SPEC)
TRUNCATION_SPEC.loader.exec_module(truncation_mass)


@pytest.mark.parametrize(('animate', 'explicit_output'), [(False, False), (True, False), (True, True)])
def test_main_preserves_animation_timestamp_and_output_branches(tmp_path, monkeypatch, animate, explicit_output):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from tdpy.paths import utc_second_timestamp

    assert microlens_caustic.utc_second_timestamp is utc_second_timestamp
    shared = Mock(return_value='20261125_123456')
    moving = Mock()
    static = Mock()
    chosen = tmp_path / 'chosen.gif' if explicit_output else None
    monkeypatch.setattr(microlens_caustic, 'utc_second_timestamp', shared)
    monkeypatch.setattr(microlens_caustic, 'run_moving_animation', moving)
    monkeypatch.setattr(microlens_caustic, 'run_example', static)
    monkeypatch.setattr(microlens_caustic, 'parse_arguments', lambda: SimpleNamespace(
        animate=animate, animation_output=chosen, frames=4, typeplotback='dark', typefileplot='pdf'))
    assert microlens_caustic.main() == 0
    if animate:
        shared.assert_called_once_with()
        output = microlens_caustic.visual_theme_path(
            microlens_caustic.prefix_visual_filename(
                chosen or EXAMPLE_PATH.parent / 'visuals/moving_lens_20261125_123456.gif'
            ), 'dark'
        )
        moving.assert_called_once_with(output, frame_count=4, typeplotback='dark')
        static.assert_not_called()
    else:
        shared.assert_not_called()
        moving.assert_not_called()
        static.assert_called_once_with(
            EXAMPLE_PATH.parent / 'visuals/chalcedon_microlens_caustic_darktheme.pdf',
            typeplotback='dark',
        )


@pytest.mark.parametrize("phase", [0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi])
def test_moving_lens_images_and_curves_obey_native_mapping(phase):
    from chalcedon.strong_lensing import LensModel

    result = microlens_caustic.evaluate_moving_lens(phase)
    lens = result["lens_position_arcsec"]
    parameters = [{"theta_E": 0.9, "center_x": lens[0], "center_y": lens[1]},
                  {"gamma1": 0.18, "gamma2": 0.04}]
    model = LensModel(["SIS", "SHEAR"])
    images = result["image_positions_arcsec"]
    mapped = np.column_stack(model.ray_shooting(images[:, 0], images[:, 1], parameters))
    np.testing.assert_allclose(mapped, np.broadcast_to(result["source_position_arcsec"], mapped.shape), atol=1e-7)
    assert len(images) in (2, 4)
    assert np.max(np.abs(images)) < 1.5
    assert np.max(np.abs(result["source_position_arcsec"])) < 0.55
    assert result["max_lens_equation_residual_arcsec"] < 1e-7
    assert len(result["curves"][0]) >= 1
    for critical_x, critical_y, caustic_x, caustic_y in zip(*result["curves"]):
        expected = model.ray_shooting(critical_x, critical_y, parameters)
        np.testing.assert_allclose(expected, (caustic_x, caustic_y), atol=1e-12)
        assert np.isfinite([critical_x, critical_y, caustic_x, caustic_y]).all()
        assert np.min(np.hypot(critical_x - lens[0], critical_y - lens[1])) > 0.5


@pytest.mark.parametrize("theme", ["white", "dark"])
def test_moving_lens_animation_has_loop_motion_and_exact_background(tmp_path, monkeypatch, capsys, theme):
    from PIL import Image
    from unittest.mock import Mock
    import hashlib
    import json
    from tdpy.serialization import file_sha256
    from tdpy.verbosity import print

    monkeypatch.setenv("TDPY_VERBOSITY", "0")
    assert microlens_caustic.file_sha256 is file_sha256
    shared = Mock(wraps=file_sha256)
    monkeypatch.setattr(microlens_caustic, "file_sha256", shared)
    path = tmp_path / "moving.gif"
    visual_path = microlens_caustic.visual_theme_path(microlens_caustic.prefix_visual_filename(path), theme)
    metadata = microlens_caustic.run_moving_animation(path, frame_count=4, typeplotback=theme)
    assert capsys.readouterr().out == ""
    assert len(metadata["frames"]) == 4
    print(f"Reading from {EXAMPLE_PATH}...")
    assert metadata["source_sha256"] == hashlib.sha256(EXAMPLE_PATH.read_bytes()).hexdigest()
    shared.assert_called_once_with(EXAMPLE_PATH)
    assert json.loads(visual_path.with_suffix(".json").read_text())["source_sha256"] == metadata["source_sha256"]
    expected_background = (255, 255, 255) if theme == "white" else (0, 0, 0)
    with Image.open(visual_path) as animation:
        assert animation.n_frames == 4 and animation.info["loop"] == 0
        frames = []
        for index in range(animation.n_frames):
            animation.seek(index)
            frame = np.asarray(animation.convert("RGB"))
            assert tuple(frame[0, 0]) == expected_background
            assert frame.std() > 10
            frames.append(frame.copy())
        assert all(np.any(first != second) for first, second in zip(frames, frames[1:]))
    original = visual_path.read_bytes()
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        microlens_caustic.run_moving_animation(path, frame_count=4, typeplotback=theme)
    assert visual_path.read_bytes() == original


def test_moving_lens_animation_narrates_paths_when_enabled(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TDPY_VERBOSITY", "1")
    path = tmp_path / "moving.gif"
    visual_path = microlens_caustic.prefix_visual_filename(path)
    microlens_caustic.run_moving_animation(path, frame_count=2)
    output = capsys.readouterr().out
    assert f"Writing to {visual_path}..." in output
    assert f"Writing to {visual_path.with_suffix('.json')}..." in output
    assert f"Reading from {EXAMPLE_PATH}..." in output


def test_moving_lens_animation_legend_stays_outside_data(tmp_path, monkeypatch):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    draw = FigureCanvasAgg.draw
    checked = []

    def check(canvas):
        draw(canvas)
        if canvas.figure.legends:
            renderer = canvas.get_renderer()
            legend = canvas.figure.legends[0].get_window_extent(renderer)
            assert not any(legend.overlaps(axis.get_window_extent(renderer)) for axis in canvas.figure.axes)
            assert not any(legend.overlaps(axis.xaxis.label.get_window_extent(renderer)) for axis in canvas.figure.axes)
            assert canvas.figure.bbox.contains(legend.x0, legend.y0)
            assert canvas.figure.bbox.contains(legend.x1, legend.y1)
            checked.append(True)

    monkeypatch.setattr(FigureCanvasAgg, "draw", check)
    microlens_caustic.run_moving_animation(tmp_path / "moving.gif", frame_count=2)
    assert len(checked) >= 2


@pytest.mark.parametrize("count", [0, 1, 1.5, True])
def test_moving_lens_animation_rejects_invalid_frame_count(tmp_path, count):
    with pytest.raises(ValueError, match="at least two"):
        microlens_caustic.run_moving_animation(tmp_path / "invalid.gif", frame_count=count)


@pytest.mark.parametrize('typeplotback', ['white', 'dark'])
@pytest.mark.parametrize('inherit', [False, True])
def test_truncation_mass_example_writes_nonblank_monotonic_curve(tmp_path, typeplotback, inherit):
    from tdpy.plotting import plot_style

    output_path = tmp_path / "truncation_mass.png"
    visual_path = truncation_mass.visual_output_path(output_path, typeplotback)

    options = {} if inherit else {'typeplotback': typeplotback}
    outer_theme = typeplotback if inherit else ('dark' if typeplotback == 'white' else 'white')
    with plot_style(outer_theme):
        radius_ratio, mass_ratio = truncation_mass.run_example(output_path, **options)

    image = mpimg.imread(visual_path)
    assert radius_ratio.shape == mass_ratio.shape == (500,)
    assert np.isfinite(mass_ratio).all()
    assert np.all(np.diff(mass_ratio) > 0)
    assert image.shape[0] > 100
    assert image.shape[1] > 100
    assert image[..., :3].min() < 0.8
    np.testing.assert_array_equal(image[0, 0], (0, 0, 0, 1) if typeplotback == 'dark' else (1, 1, 1, 1))


@pytest.mark.parametrize('typeplotback', ['white', 'dark'])
def test_truncation_mass_example_writes_bokeh_html(tmp_path, monkeypatch, typeplotback):
    pytest.importorskip("bokeh")
    from bokeh.models import Axis, Plot
    import tdpy.plotting as plotting

    save = plotting.save_bokeh_html

    def capture_and_save(figure, *args, **kwargs):
        result = save(figure, *args, **kwargs)
        background, foreground = plotting.plot_background_colors(typeplotback)
        assert all(plot.background_fill_color == background for plot in figure.select({'type': Plot}))
        assert all(axis.major_label_text_color == foreground for axis in figure.select({'type': Axis}))
        return result

    monkeypatch.setattr(plotting, 'save_bokeh_html', capture_and_save)
    output_path = truncation_mass.run_bokeh_example(
        tmp_path / "truncation_mass.html", typeplotback=typeplotback
    )

    assert output_path.is_file()
    assert ('darktheme' in output_path.stem.split('_')) == (typeplotback == 'dark')
    assert "Bokeh" in output_path.read_text(encoding="utf-8")


def test_truncation_mass_cli_preserves_timestamped_outputs(tmp_path, monkeypatch):
    import sys

    pytest.importorskip('bokeh')
    monkeypatch.setattr(truncation_mass, '__file__', str(tmp_path / 'plot_truncation_mass.py'))
    monkeypatch.setattr(sys, 'argv', ['plot_truncation_mass.py', '--bokeh'])
    timestamps = iter(['20261128_100000', '20261128_100001', '20261128_100001', '20261128_100002'])
    monkeypatch.setattr(truncation_mass, 'utc_second_timestamp', lambda: next(timestamps), raising=False)

    truncation_mass.main()
    truncation_mass.main()
    outputs = [tmp_path / 'visuals' / f'chalcedon_truncation_mass_{stamp}.{extension}'
               for stamp in ('20261128_100000', '20261128_100001')
               for extension in ('png', 'html')]
    originals = [output.read_bytes() for output in outputs]
    with pytest.raises(FileExistsError):
        truncation_mass.main()
    assert [output.read_bytes() for output in outputs] == originals


def test_truncation_mass_cli_separates_dark_and_white_outputs(tmp_path, monkeypatch):
    import sys

    pytest.importorskip('bokeh')
    monkeypatch.setattr(truncation_mass, '__file__', str(tmp_path / 'plot_truncation_mass.py'))
    monkeypatch.setattr(truncation_mass, 'utc_second_timestamp', lambda: '20261128_100000')
    monkeypatch.setattr(sys, 'argv', ['plot_truncation_mass.py', '--bokeh'])
    truncation_mass.main()
    monkeypatch.setattr(sys, 'argv', ['plot_truncation_mass.py', '--bokeh', '--typevisuback', 'dark'])
    truncation_mass.main()
    directory = tmp_path / 'visuals'
    for extension in ('png', 'html'):
        assert (directory / f'chalcedon_truncation_mass_20261128_100000.{extension}').is_file()
        assert (directory / f'chalcedon_truncation_mass_20261128_100000_darktheme.{extension}').is_file()
    with pytest.raises(FileExistsError):
        truncation_mass.main()
    colliding_html = tmp_path / 'visuals/chalcedon_truncation_mass_20261128_100002.html'
    colliding_html.write_bytes(b'preserve')
    with pytest.raises(FileExistsError):
        truncation_mass.main()
    assert colliding_html.read_bytes() == b'preserve'
    assert not (tmp_path / 'visuals/chalcedon_truncation_mass_20261128_100002.png').exists()


@pytest.mark.parametrize(('function_name', 'extension'), [('run_example', 'png'), ('run_bokeh_example', 'html')])
@pytest.mark.parametrize('dangling', [False, True])
def test_truncation_mass_direct_output_refuses_collisions(tmp_path, function_name, extension, dangling):
    requested = tmp_path / f'truncation_mass.{extension}'
    destination = truncation_mass.prefix_visual_filename(requested)
    if dangling:
        destination.symlink_to(tmp_path / 'missing')
    else:
        destination.write_bytes(b'preserve')

    with pytest.raises(FileExistsError):
        getattr(truncation_mass, function_name)(requested)

    assert destination.is_symlink() if dangling else destination.read_bytes() == b'preserve'


def test_truncation_mass_notebook_preserves_previous_figure(tmp_path, monkeypatch):
    import json
    import sys
    import tdpy.paths

    repository = tmp_path / 'chalcedon'
    repository.mkdir()
    (repository / 'pyproject.toml').touch()
    (repository / 'examples').mkdir()
    monkeypatch.chdir(repository)
    monkeypatch.setitem(sys.modules, 'plot_truncation_mass', truncation_mass)
    timestamps = iter(['20261128_100000', '20261128_100001'])
    monkeypatch.setattr(tdpy.paths, 'utc_second_timestamp', lambda: next(timestamps))
    notebook = json.loads(TRUNCATION_PATH.with_name('truncation_mass.ipynb').read_text())
    source = next(''.join(cell['source']) for cell in notebook['cells']
                  if 'from plot_truncation_mass import run_example' in ''.join(cell['source']))

    exec(source, {})
    first = repository / 'examples/visuals/chalcedon_truncation_mass_20261128_100000.png'
    original = first.read_bytes()
    exec(source, {})

    assert first.read_bytes() == original
    assert (repository / 'examples/visuals/chalcedon_truncation_mass_20261128_100001.png').is_file()


@pytest.mark.parametrize('typeplotback', ['white', 'dark'])
@pytest.mark.parametrize('inherit', [False, True])
def test_microlens_example_writes_finite_pipeline_maps(tmp_path, typeplotback, inherit):
    from tdpy.plotting import plot_style

    output_path = tmp_path / "microlens_caustic.png"
    visual_path = microlens_caustic.visual_theme_path(
        microlens_caustic.prefix_visual_filename(output_path), typeplotback
    )

    options = {} if inherit else {'typeplotback': typeplotback}
    outer_theme = typeplotback if inherit else ('dark' if typeplotback == 'white' else 'white')
    with plot_style(outer_theme):
        original = dict(microlens_caustic.plt.rcParams)
        output = microlens_caustic.run_example(output_path, **options)
        assert dict(microlens_caustic.plt.rcParams) == original

    image = mpimg.imread(visual_path)
    assert visual_path.is_file()
    assert output["magn"].shape == (100, 100)
    assert output["defltotl"].shape == (10000, 2)
    assert np.isfinite(output["magn"]).all()
    assert len(output["contours"]) >= 1
    assert image.shape[0] > 100
    assert image.shape[1] > 100
    assert image[..., :3].min() < 0.8
    np.testing.assert_array_equal(image[0, 0], (0, 0, 0, 1) if typeplotback == 'dark' else (1, 1, 1, 1))


def test_microlens_dark_output_does_not_replace_white(tmp_path):
    output = tmp_path / 'microlens.png'
    microlens_caustic.run_example(output)
    white = tmp_path / 'chalcedon_microlens.png'
    original = white.read_bytes()
    microlens_caustic.run_example(output, typevisuback='dark')
    dark = tmp_path / 'chalcedon_microlens_darktheme.png'
    assert white.read_bytes() == original
    assert dark.is_file()
    np.testing.assert_array_equal(mpimg.imread(dark)[0, 0], (0, 0, 0, 1))
    with pytest.raises(FileExistsError):
        microlens_caustic.run_example(output, typevisuback='dark')