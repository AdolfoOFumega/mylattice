"""Settings of the GUI kept between sessions (network folders, last file), in the user configuration folder."""
import json
import os


def config_folder():
    try:
        from platformdirs import user_config_dir
        return user_config_dir("mylattice", appauthor=False)
    except ImportError:                                       # pragma: no cover
        return os.path.join(os.path.expanduser("~"), ".mylattice")


def _path():
    return os.path.join(config_folder(), "gui.json")


def load():
    try:
        with open(_path()) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save(**changes):
    data = load()
    data.update(changes)
    try:
        os.makedirs(config_folder(), exist_ok=True)
        with open(_path(), "w") as f:
            json.dump(data, f, indent=1)
    except OSError:                                           # read-only home: settings are not kept
        pass
    return data
