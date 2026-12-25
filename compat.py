"""Shared setup for all notebooks: the book's plot style and small mglearn fixes.

mglearn is the helper library written by the book's authors. Its last release
predates current matplotlib, so its `heatmap` function crashes, and it loads the
Boston Housing data from a server that is not always reachable. One of its NMF
models also stops far too early in current scikit-learn, and its bar chart of
coefficients labels the wrong bars. Importing this module replaces these functions,
helps Python find the Graphviz program on Windows, and applies the authors' plot
style. It also downloads the movie reviews of Chapter 7.
"""
import hashlib
import os
import shutil
import tarfile
import time
import urllib.request
import warnings
from pathlib import Path

import graphviz
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cycler import cycler
from sklearn.datasets import fetch_openml, get_data_home
from sklearn.decomposition import NMF
from sklearn.utils import Bunch

with warnings.catch_warnings():
    # mglearn contains an old-style "\s" string that Python 3.12 warns about
    warnings.simplefilter("ignore", SyntaxWarning)
    import mglearn


def heatmap(values, xlabel, ylabel, xticklabels, yticklabels, cmap=None,
            vmin=None, vmax=None, ax=None, fmt="%0.2f"):
    """Annotated heatmap with the same arguments as `mglearn.tools.heatmap`.

    The original loops over `img.get_array()`, which used to be flat but is a
    2D array since matplotlib 3.8. Flattening it is the actual fix.
    """
    if ax is None:
        ax = plt.gca()
    img = ax.pcolor(values, cmap=cmap, vmin=vmin, vmax=vmax)
    img.update_scalarmappable()
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks(np.arange(len(xticklabels)) + .5, xticklabels)
    ax.set_yticks(np.arange(len(yticklabels)) + .5, yticklabels)
    ax.set_aspect(1)

    for path, color, value in zip(img.get_paths(), img.get_facecolors(),
                                  img.get_array().ravel()):
        x, y = path.vertices[:-2, :].mean(0)
        # black text on light cells, white text on dark cells
        text_color = "k" if np.mean(color[:3]) > 0.5 else "w"
        ax.text(x, y, fmt % value, color=text_color, ha="center", va="center")
    return img


def visualize_coefficients(coefficients, feature_names, n_top_features=25):
    """Bar chart of the smallest and largest coefficients, as in mglearn.

    The original puts each label one position too far to the right, because
    matplotlib now centers the bars. Every word would then name its neighbor's bar.
    """
    coef = np.asarray(coefficients).ravel()
    order = np.argsort(coef)
    shown = np.hstack([order[:n_top_features], order[-n_top_features:]])
    positions = np.arange(len(shown))
    plt.figure(figsize=(15, 5))
    plt.bar(positions, coef[shown],
            color=[mglearn.cm2(1) if c < 0 else mglearn.cm2(0) for c in coef[shown]])
    plt.xticks(positions, np.asarray(feature_names)[shown], rotation=60,
               ha="right", rotation_mode="anchor")
    plt.margins(x=0.01)
    plt.ylabel("Coefficient magnitude")
    plt.xlabel("Feature")


def load_boston():
    """Boston Housing data, which scikit-learn removed in version 1.2.

    Downloaded once from OpenML (dataset 531) and then kept in the data folder.
    """
    raw = fetch_openml(data_id=531, as_frame=True,
                       data_home=Path(__file__).parent / "data")
    return Bunch(data=raw.data.astype(float).to_numpy(),
                 target=raw.target.astype(float).to_numpy(),
                 feature_names=np.array(raw.data.columns))


IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"


def download(url, target, attempts=5, pause=5):
    """Download a file. Tries again, because the server does not always answer."""
    partial = target.with_name(target.name + ".part")  # never leaves half a file as target
    for attempt in range(1, attempts + 1):
        try:
            urllib.request.urlretrieve(url, partial)
            partial.replace(target)
            return
        except OSError as error:
            print(f"Download attempt {attempt} of {attempts} failed: {error}")
            time.sleep(pause)
    raise OSError(f"The server did not answer. Try again later, or download {url} "
                  f"in your browser and save it in the folder {target.parent}")


def fetch_imdb():
    """Folder with the 50,000 labeled IMDb movie reviews (Chapter 7).

    The first call downloads 84 MB from Stanford and unpacks 50,000 small text files
    into scikit-learn's data folder. The 50,000 reviews without labels are skipped,
    because the book deletes them.
    """
    folder = Path(get_data_home()) / "imdb"
    reviews = folder / "aclImdb"
    parts = [reviews / a / b for a in ["train", "test"] for b in ["neg", "pos"]]
    if all(p.is_dir() and len(os.listdir(p)) == 12500 for p in parts):
        return reviews

    folder.mkdir(exist_ok=True)
    archive = folder / "aclImdb_v1.tar.gz"
    if not archive.exists():
        download(IMDB_URL, archive)
    if hashlib.md5(archive.read_bytes()).hexdigest() != "7c2ac02c03563afcf9b574c7e56c153a":
        raise OSError(f"{archive} is damaged. Please delete it and try again.")

    def labeled_only(member, path):
        member = tarfile.data_filter(member, path)  # refuses unsafe paths
        return None if "/unsup" in member.name else member

    with tarfile.open(archive) as tar:
        tar.extractall(folder, filter=labeled_only)
    return reviews


@mglearn.plot_nmf.memory.cache
def nmf_faces(X_train, X_test):
    """Test faces rebuilt by NMF with 10, 50, 100 and 500 components (Chapter 3).

    Same as mglearn's function, except for 500 components: from its default start,
    scikit-learn stops there after 2 steps with a poor result. A random start avoids
    this. The limit of 60 steps keeps the running time to a few minutes.
    """
    reduced_images = []
    for n_components in [10, 50, 100, 500]:
        extra = dict(init="random", max_iter=60) if n_components == 500 else {}
        nmf = NMF(n_components=n_components, random_state=0, **extra).fit(X_train)
        reduced_images.append(np.dot(nmf.transform(X_test), nmf.components_))
    return reduced_images


mglearn.plot_nmf.nmf_faces = nmf_faces
mglearn.tools.heatmap = heatmap
mglearn.tools.visualize_coefficients = visualize_coefficients
# also used by mglearn's own load_extended_boston
mglearn.datasets.load_boston = load_boston

# The Graphviz installer for Windows does not add its folder to PATH by itself.
# This only affects the running notebook, not the system settings.
graphviz_bin = Path(r"C:\Program Files\Graphviz\bin")
if shutil.which("dot") is None and graphviz_bin.exists():
    os.environ["PATH"] += os.pathsep + str(graphviz_bin)
# PNG diagrams are displayed everywhere, including on GitHub
graphviz.set_jupyter_format("png")

# Plot and print style from the authors' preamble.py
plt.rcParams["image.cmap"] = "viridis"
plt.rcParams["image.interpolation"] = "none"
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["lines.linewidth"] = 2
plt.rcParams["legend.numpoints"] = 1
plt.rc("axes", prop_cycle=(
    cycler("color", mglearn.plot_helpers.cm_cycle.colors)
    + cycler("linestyle", ["-", "-", "--", (0, (3, 3)), (0, (1.5, 1.5))])))
np.set_printoptions(precision=3, suppress=True)
pd.set_option("display.max_columns", 8)
pd.set_option("display.precision", 2)
