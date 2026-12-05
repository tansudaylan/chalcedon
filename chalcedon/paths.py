"""Repository-local runtime paths for Chalcedon."""

from pathlib import Path

from tdpy.paths import RepositoryPaths
from pathlib import Path


PATH_ENV_VAR = "CHALCEDON_PATH"
_REPOSITORY_PATHS = RepositoryPaths(PATH_ENV_VAR)

get_repository_path = _REPOSITORY_PATHS.get_repository_path
get_data_path = _REPOSITORY_PATHS.get_data_path
get_visuals_path = _REPOSITORY_PATHS.get_visuals_path


def prefix_visual_filename(path):
	"""Return a visual output path whose basename starts with ``chalcedon_``."""
	return_string = isinstance(path, str)
	path = Path(path)
	if not path.name.startswith('chalcedon_'):
		path = path.with_name(f'chalcedon_{path.name}')
	return str(path) if return_string else path


def prefix_visual_filename(path):
	"""Return a visual path whose basename starts with ``chalcedon_``."""
	return_string = isinstance(path, str)
	path = Path(path)
	if not path.name.startswith('chalcedon_'):
		path = path.with_name(f'chalcedon_{path.name}')
	return str(path) if return_string else path