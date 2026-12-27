# UBathy

`UBathy` is an open-source software written in Python to estimate nearshore bathymetries from videos of calibrated camera images and/or georeferenced planviews.

### Description
`UBathy` extracts wave modes from videos of waves propagating in the nearshore. Each mode has a frequency and a wavenumber that changes in space with the water depth. The bathymetry is the one that best fits the dispersion relationship of surface waves to the frequencies and wavenumbers of all the modes. Finally, bathymetries estimated at different times are aggregated with a Kalman filter.

The videos can be recorded from fixed cameras, such as those of Argus-type video monitoring stations, or from moving ones, such as those of drones or satellites. They can be formed from camera images, which must be calibrated, or from georeferenced planviews. The calibration of the images and the generation of the planviews, which are necessary in the case of drones, can be done with the software [UBasic](https://github.com/Ulises-ICM-UPC/UBasic), [UCalib](https://github.com/Ulises-ICM-UPC/UCalib) or [UDrone](https://github.com/Ulises-ICM-UPC/UDrone). The algorithm and the methodology are described in detail in

> *Calvete, D.; Simarro, G.; Bergsma, E.W.J. Video-Based Bathymetric Inversion: A Systematic Assessment of Methodological Choices Using UBathy v3.0. Remote Sens. In preparation*

The process consists of the following steps:

 1. [Video setup](#video-setup)
 2. [Generation of meshes](#generation-of-meshes)
 3. [Mode decomposition](#mode-decomposition)
 4. [Wavenumber computation](#wavenumber-computation)
 5. [Bathymetry estimation](#bathymetry-estimation)
 6. [Kalman filtering](#kalman-filtering)

In what follows, the videos formed from calibrated camera images are called oblique videos, and those formed from georeferenced planviews are called planview videos. Planview videos are always processed on the pixels of the planviews. Oblique videos can be processed in two ways, depending on the parameter `via_planviews`:

- `true`: the oblique frames are first converted into planviews, and then processed as such.
- `false`: the modes are computed on a set of pixels of the oblique frames, and the wavenumbers on a different mesh.

### Requirements and project structure
`UBathy` requires Python 3 and the following dependencies:
- OpenCV (5.1.0)
- NumPy (2.5.5)
- SciPy (1.18.1)
- matplotlib (3.11.2)
- Shapely (2.2.0)

The versions in parentheses are those with which the software has been tested, with Python 3.13. Shapely is only used for oblique videos with `via_planviews = false`, but it must always be installed. The command line tool [FFmpeg](https://ffmpeg.org) is also required to reduce the frame rate of video files (see `frame_rate` in [Video setup](#video-setup)).

The structure of the project is the following:
* `example.py`
* `example_notebook.ipynb`
* **`ubathy`**
  * `ubathy.py`
  * `ulises_ubathy.py`
* **`example`**
  * **`data`**
    * `boundary_xy.txt`
    * `parameters.json`
    * `videos4dates.json`
    * **`videos`**
      * **`<video01>`** (from a video file)
        * `<anyname>cal.txt` and `<anyname>zs.txt`, or `<anyname>crxyz<anyname>.txt`
        * `<anyname>.mp4` (.avi or .mov)
      * **`<video02>`** (from frames)
        * `<anyname>cal.txt` and `<anyname>zs.txt`, or `<anyname>crxyz<anyname>.txt`
        * **`frames`**
          * `<anyname>000000000000.png`
          * . . .
      * . . .
    * **`ground_truth`** (optional)
      * `<date01>_GT_xyz.txt`
      * . . .
  * **`output`**
    * **`numerics`**
      * `mesh_B.txt`
      * **`bathymetries`**
        * `<date01>.txt`
        * `<date01>_xyze.txt`
        * `<date01>_GT.txt`
        * . . .
      * **`bathymetries_Kalman`**
        * `<date01>.txt`
        * `<date01>_GT.txt`
        * . . .
    * **`plots`**
      * `mesh_B.png`
      * **`bathymetries`**
        * `<date01>.png`
        * . . .
      * **`bathymetries_Kalman`**
        * `<date01>.png`
        * . . .
  * **`scratch`**
    * **`videos`**
      * **`<video01>`**
        * `crxyz.txt` (*)
        * **`frames`**
          * `<anyname>000000000000.png` (*)
          * . . .
      * . . .
    * **`numerics`**
      * **`<video01>`**
        * `mesh_MK.npz` (*)
        * **`modes`**
          * `t<time>.npz`
          * . . .
        * **`wavenumbers`**
          * `t<time>.npz`
          * . . .
      * . . .
    * **`plots`**
      * **`<video01>`**
        * `mesh_MK.jpg` (*)
        * **`modes`**
          * `t<time>_<mode>.jpg`
          * `t<time>_<mode>_filtered.jpg`
          * . . .
        * **`wavenumbers`**
          * `t<time>_<mode>.jpg`
          * . . .
      * . . .

(*) For oblique videos with `via_planviews = false`, the frames are `.npz` files, there is no `crxyz.txt`, and there are two meshes, `mesh_M` and `mesh_K`, instead of `mesh_MK`.

In this document, the numbers in `<video01>`, `<video02>`, `<date01>`, etc. only indicate that they are different videos or dates; the names do not have to include them. The folder of each video can have any name, while the dates must be in format `yyyyMMddhhmm`.

The modules of `UBathy` are in the folder **`ubathy`**. The user provides the folder **`data`**; the folders **`output`** and **`scratch`** are generated by the code. Folder **`scratch`** contains auxiliary files that can be deleted once the bathymetries have been obtained.

The folder **`example`** contains the same scene in the four allowed types of input:

| Folder | Type of video | Input |
|:--|:--:|:--:|
| `2020080108_obl_mp4_c04` | oblique | video file |
| `2020080108_obl_png_c04` | oblique | frames |
| `2020080108_pln_mp4_c03` | planview | video file |
| `2020080108_pln_png_c03` | planview | frames |

In `videos4dates.json`, the first date combines the four videos, and each of the other four dates uses only one of them. These four dates are fictitious: they allow the results of each type of input to be compared, and the Kalman filter to be run.

To run it, execute `python example.py` in a terminal, from the main folder of the project. To process other data, set `pathFldMain` in `example.py` to the path of the corresponding folder. Alternatively, the steps can be run one by one, as described below, with the Jupyter Notebook `example_notebook.ipynb`, which must be opened from the same folder. First, import the modules and set the main path:


```python
import os
import sys
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, 'ubathy')
import ubathy
pathFldMain = 'example'
```

### Parameters
The parameters are set in the file `parameters.json` in the folder **`data`**. There are two types of parameters:

- **Main parameters**: they must be included in `parameters.json`. The tables show their values in the example.
- **Advanced parameters**: they only need to be included in `parameters.json` to change their default values, which are shown in the tables.

The parameters of each step are described in its section. The main parameters for general control are:

| Parameter | Description | Example value | Suggested range | Units |
|:--|:--|:--:|:--:|:--:|
| `overwrite` | delete and recompute (`true`) or preserve (`false`) the results of previous runs | true | _-_ | _-_ |
| `generate_scratch_plots` | generate auxiliary plots in **`scratch/plots`** | true | _-_ | _-_ |
| `clean_scratch` | delete the folder **`scratch`** after the bathymetry estimation | false | _-_ | _-_ |
| `clean_videos_in_data` | empty the video folders in **`data/videos`** after the mode decomposition | false | _-_ | _-_ |

**Warning**: `clean_videos_in_data = true` permanently deletes everything in _all_ the video folders in **`data/videos`** (videos, frames and text files), even if they are not listed in `videos4dates.json`. These files cannot be recovered: use it only if you have a copy.

With `overwrite = true`, the first step deletes the folders **`scratch`** and **`output`**, and all the results are computed again. This also deletes the bathymetries of dates that are no longer in `videos4dates.json`. With `overwrite = false`, existing results are not recomputed, even if the parameters have changed: use it only to resume a run or to add new dates to the existing bathymetries, e.g. for the Kalman filter, with the same parameters. If a run was interrupted, delete the folder **`scratch/videos/<video>`** (if interrupted in the first step) or **`scratch/numerics/<video>/modes`** (if in the third one) of the video being processed before resuming: otherwise, its incomplete results are taken as complete.

To check the values of all the parameters, run:


```python
ubathy.Inform_UBathy(pathFldMain, 0)
```

## Video setup
The first step prepares the frames of the videos. Each video has its own folder **`data/videos/<video>`**, which contains either a video file (`.mp4`, `.avi` or `.mov`) with any name, or a folder **`frames`** with the frames.

The frames must be named `<anyname><milliseconds>.png`, where `<milliseconds>` is the time with 12 digits (e.g. `whatever5645_000000000533.png`), and can end with `plw` (`<anyname><milliseconds>plw.png`). They are assumed to be equally spaced in time.

The same folder must also contain some text files, which depend on the type of video.

#### Oblique videos
Two files are required:
* `<anyname>cal.txt`: One line for each parameter of the camera calibration, in the order of the table, with
>`value`

| Magnitudes | Variables | Units |
|:--|:--:|:--:|
| Camera position coordinates | `xc`, `yc`, `zc` | _m_ |
| Camera orientation angles | `ph`, `sg`, `ta` | _rad_ |
| Lens radial distortion (parabolic, quartic) | `k1a`, `k2a` | _-_ |
| Lens tangential distortion (parabolic, quartic) | `p1a`, `p2a` | _-_ |
| Pixel size | `sca`, `sra` | _-_ |
| Decentering | `oc`, `or` | _pixel_ |
| Image size | `nc`, `nr` | _pixel_ |
| Calibration error | `errorT` | _pixel_ |

* `<anyname>zs.txt`: One line, for the position of the water surface during the recording of the video, with
>`z-coordinate-free-surface`

In `<anyname>cal.txt`, any text after the values is ignored. Additional lines are also ignored, but they must start with a number or with `#`. This file can be obtained with the [UBasic](https://github.com/Ulises-ICM-UPC/UBasic) software.

#### Planview videos
One file is required, with the correspondence between pixels and coordinates:
* `<anyname>crxyz<anyname>.txt`: One line for each corner pixel, in any order, with
>`pixel-column`, `pixel-row`, `x-coordinate`, `y-coordinate`, `z-coordinate-free-surface`

Pixel columns and rows start at 0. The planview must be a rectangle, which can be rotated, and the free surface must be the same at the four corners. This file can be obtained with the [UDrone](https://github.com/Ulises-ICM-UPC/UDrone) software.

In all the text files, quantities on the same line must be separated by at least one blank space. All the coordinates must be given in the coordinate system in which the bathymetry is going to be obtained, with the `z`-axis directed upwards.

### Run video setup
The main parameters of this step are:

| Parameter | Description | Example value | Suggested range | Units |
|:--|:--|:--:|:--:|:--:|
| `via_planviews` | process the oblique videos through planviews | true | _-_ | _-_ |
| `delta_MK` | distance between nodes for modes and wavenumbers, and pixel size of the planviews | 5.0 | _-_ | _m_ |
| `frame_rate` | goal frame rate; 0 to use all the frames | 3.0 | _-_ | _1/s_ |

The goal resolution of the planviews is `1/delta_MK` pixels per meter. If the frame rate of a video, or the resolution of the planviews provided by the user, is higher than the goal one, it is reduced; if it is lower, it is not increased. The frame rate is reduced by keeping one out of every _n_ frames, so the final value is only approximately `frame_rate`.

Run the code to obtain the frames:


```python
ubathy.CreatePlanviewFrames(pathFldMain)
```

As a result, for each video, the planviews to be processed are saved in the folder **`scratch/videos/<video>/frames`**, and the corresponding file `crxyz.txt` in **`scratch/videos/<video>`** (with its original name if the resolution of the planviews provided by the user is not changed). If the planviews provided by the user need no changes, they are read from **`data`** and not copied. The planviews obtained from oblique videos cover a rectangle that contains the polygon in `boundary_xy.txt` (see [Generation of meshes](#generation-of-meshes)), with a margin of 2.5 `delta_MK`. The final frame rate and resolution are shown on the screen, with an orange dot if they are far from the goal ones. This is the case of the frame rate in the example, since the videos have only 1.9 frames per second.

For oblique videos with `via_planviews = false`, this step generates the mesh for the modes, `mesh_M.npz`, and the files in **`scratch/videos/<video>/frames`** contain only the intensity of the frames at its nodes.

## Generation of meshes
The second step generates the meshes in which modes, wavenumbers and bathymetries are computed:

| Mesh | Use | Description | Distance between nodes |
|:--|:--|:--|:--:|
| `mesh_MK` | modes and wavenumbers | pixels of the planviews | `delta_MK` |
| `mesh_M` (*) | modes | pixels of the oblique frames, from a mesh of equilateral triangles | `delta_MK` (approx.) |
| `mesh_K` (*) | wavenumbers | square mesh within the region covered by `mesh_M` | `delta_MK` |
| `mesh_B` | bathymetries | square mesh within the region of interest | `delta_B` |

(*) Instead of `mesh_MK`, for oblique videos with `via_planviews = false`.

`mesh_B` is common to all the videos, while the other meshes are specific to each video. If the planviews provided by the user have pixels larger than `delta_MK`, the distance between the nodes of `mesh_MK` is the size of these pixels. The region of interest is a polygon given in the folder **`data`**:
* `boundary_xy.txt`: One line for each vertex (minimum 3) with
>`x-coordinate`, `y-coordinate`

### Run generation of meshes
In addition to `delta_MK`, already described, this step has the following main parameter:

| Parameter | Description | Example value | Suggested range | Units |
|:--|:--|:--:|:--:|:--:|
| `delta_B` | distance between nodes for bathymetries | 5.0 | _-_ | _m_ |

Run the code to generate the meshes:


```python
ubathy.CreateMeshes(pathFldMain)
```

As a result, the following file is created in the folder **`output/numerics`**:
* `mesh_B.txt`: One line for each node with
>`x-coordinate`, `y-coordinate`

The meshes of each video are created in the folder **`scratch/numerics/<video>`**. The plot of `mesh_B` is in the folder **`output/plots`** and, if `generate_scratch_plots = true`, those of the other meshes are in **`scratch/plots/<video>`**.

## Mode decomposition
The third step decomposes the videos into wave modes, each one with its period. Prior to the decomposition, a Robust Principal Component Analysis (Robust PCA) can be applied to reduce the noise in the frames. There are three decomposition methods, and several of them can be used at the same time:

- `DMD`: Dynamic Mode Decomposition.
- `EOF`: Empirical Orthogonal Functions.
- `HMD`: Harmonic Mode Decomposition, which extracts one by one the harmonics that explain most of the signal.

The decomposition is performed on sub-videos. Every `time_step`, a new set of sub-videos starts, with one sub-video for each length in `time_windows`. The code also needs a time `max_period` before and after each sub-video. Therefore, videos shorter than the maximum of `time_windows` plus twice `max_period` (120 s in the example) are not processed.

### Run mode decomposition
The main parameters of this step are:

| Parameter | Description | Example value | Suggested range | Units |
|:--|:--|:--:|:--:|:--:|
| `time_step` | time between the starts of consecutive sub-videos | 30.0 | 1.0-60 | _s_ |
| `time_windows` | lengths of the sub-videos | [60.0, 90.0] | 30-150 | _s_ |
| `candes_iterations` | maximum number of iterations of the Robust PCA; 0 not to apply it | 0 | 40-80 | _-_ |
| `decomposition_methods` | decomposition methods | ["DMD"] | _-_ | _-_ |
| `min_period` | minimum wave period | 3.0 | _-_ | _s_ |
| `max_period` | maximum wave period | 15.0 | _-_ | _s_ |

and the advanced ones:

| Parameter | Description | Default value | Suggested range | Units |
|:--|:--|:--:|:--:|:--:|
| `decomposition_rank` | maximum number of modes for each sub-video and method | 6 | _-_ | _-_ |
| `decomposition_variance` | minimum fraction of the variance explained by a mode; it must be positive for `HMD` | 0.01 | _-_ | _-_ |
| `max_wstd_over_w` | maximum relative variability of the frequency of a mode (only for `EOF`) | 0.2 | _-_ | _-_ |

Run the code to decompose the videos:


```python
ubathy.ObtainWAndModes(pathFldMain)
```

As a result, for each video, a file `t<time>.npz` is created in the folder **`scratch/numerics/<video>/modes`** for each start time `<time>` of the sub-videos, in seconds from the first frame, if any mode is found. For all the modes of the sub-videos that start at that time, it contains the periods (`Ts`), the angular frequencies (`ws`) and the phases at the nodes of the mesh (`phasess`). If `generate_scratch_plots = true`, the plots of the phase and amplitude of each mode, `t<time>_<mode>.jpg`, are in the folder **`scratch/plots/<video>/modes`**.

## Wavenumber computation
The fourth step computes the wavenumbers of each mode from the spatial structure of its phase. The wavenumber at a point is obtained by fitting a plane to the phases in its neighborhood with a RANSAC algorithm. The wavenumber is computed for `n_neighborhoods_K` neighborhoods of different size at each point. Their radii are proportional to the wavelengths that correspond to the period of the mode at different depths between `min_depth` and `max_depth`. If the modes have been computed on planviews, the phases can be filtered beforehand to remove the wavelengths that are too short for `min_depth`.

### Run wavenumber computation
The main parameters of this step are:

| Parameter | Description | Example value | Suggested range | Units |
|:--|:--|:--:|:--:|:--:|
| `min_depth` | minimum depth of inversion | 0.5 | _-_ | _m_ |
| `max_depth` | maximum depth of inversion | 6.0 | _-_ | _m_ |
| `phasor_filtering` | filter the phases (only for planviews) | true | _-_ | _-_ |
| `n_neighborhoods_K` | number of neighborhoods at each point | 3 | 2-5 | _-_ |
| `n_iter_K` | maximum number of iterations of the RANSAC algorithm | 100 | _-_ | _-_ |

and the advanced one:

| Parameter | Description | Default value | Suggested range | Units |
|:--|:--|:--:|:--:|:--:|
| `coeff_radius_K` | ratio between the neighborhood radius and the wavelength | 0.60 | 0.40-0.60 | _-_ |

Run the code to compute the wavenumbers:


```python
ubathy.ObtainK(pathFldMain)
```

As a result, for each file `t<time>.npz` with modes, a file with the same name is created in the folder **`scratch/numerics/<video>/wavenumbers`**. It contains, among other quantities, the wavenumbers (`kss`) for each mode, node and neighborhood, which are _`NaN`_ where they could not be computed. If `generate_scratch_plots = true`, the plots of the wavenumbers of each mode, `t<time>_<mode>.jpg`, are in the folder **`scratch/plots/<video>/wavenumbers`**, and those of the filtered phases, `t<time>_<mode>_filtered.jpg`, in **`scratch/plots/<video>/modes`**.

## Bathymetry estimation
The fifth step estimates the bathymetries from the frequencies and wavenumbers of the modes. The videos to be used for each bathymetry are given in the folder **`data`**:
* `videos4dates.json`: One entry for each bathymetry, identified by its `<date>` in format `"yyyyMMddhhmm"`, with
>`"<date01>"`: [`"<video01>"`, `"<video02>"`, . . .]

In all the steps, only the videos listed in this file are processed. The same video can be used for several dates.

The bed elevation at a point is the one that best fits the dispersion relationship to the pairs of frequency and wavenumber in its neighborhood, whose radius is proportional to the wavelength. The fit is expressed in terms of _gamma_ = _w_<sup>2</sup>/(_g_ _k_), where _w_ is the angular frequency, _k_ the wavenumber and _g_ the gravitational acceleration. As a quality criterion, a pair is discarded if the standard deviation of _gamma_ around its point, or the difference between _gamma_ and its local mean, exceeds a critical value.

If a Ground Truth bathymetry is available for a date, it can be given in the folder **`data/ground_truth`** to be compared with the estimated one:
* `<date>_GT_xyz.txt`: One line for each point with
>`x-coordinate`, `y-coordinate`, `z-coordinate-bathymetry`

### Run bathymetry estimation
In addition to `min_depth` and `max_depth`, already described, this step has the following advanced parameters:

| Parameter | Description | Default value | Suggested range | Units |
|:--|:--|:--:|:--:|:--:|
| `gamma_std_cutoff` | critical value for the variability of _gamma_ | 0.075 | 0.060-0.090 | _-_ |
| `coeff_radius_B` | ratio between the neighborhood radius and the wavelength | 0.20 | 0.10-0.30 | _-_ |
| `zb_search_range` | maximum difference between the bed elevation and its first approximation | 5.0 | _-_ | _m_ |

Run the code to estimate the bathymetries:


```python
ubathy.ObtainB(pathFldMain)
```

As a result, for each `<date>` in `videos4dates.json`, the following files are created in the folder **`output/numerics/bathymetries`**:
* `<date>.txt`: One line for each node of `mesh_B.txt`, in the same order, with
>`z-coordinate-bathymetry`, `self-error`
* `<date>_xyze.txt`: One line for each node of `mesh_B.txt`, in the same order, with
>`x-coordinate`, `y-coordinate`, `z-coordinate-bathymetry`, `self-error`
* `<date>_GT.txt` (only if there is Ground Truth): One line for each node of `mesh_B.txt`, in the same order, with
>`z-coordinate-ground-truth`

The self-error is the standard deviation of the estimated bathymetry in the neighborhood of the node. The values are _`NaN`_ where the bathymetry could not be estimated; if this happens at all the nodes, no files are created for that date. The plots of the bathymetry, the self-error and, if there is Ground Truth, the difference between the bathymetry and the Ground Truth, are in the folder **`output/plots/bathymetries`**.

## Kalman filtering
The sixth step aggregates the bathymetries obtained at different times with a Kalman filter, which is applied independently at each node. The filter uses all the files `<date>.txt` in the folder **`output/numerics/bathymetries`**, which must have been obtained with the same `mesh_B.txt`.

The filtered bathymetry of a date is obtained from the bathymetry of that date and those of the previous `Kalman_memory_days`. The self-error of each bathymetry is used as its standard deviation. Between two dates, the variance of the bed elevation increases by `variance_per_day` times the elapsed time in days: the larger `variance_per_day`, the smaller the weight of the previous bathymetries.

### Run Kalman filtering
The main parameters of this step are:

| Parameter | Description | Example value | Suggested range | Units |
|:--|:--|:--:|:--:|:--:|
| `Kalman_start` | first date to be filtered | "202007250800" | _-_ | `"yyyyMMddhhmm"` |
| `Kalman_end` | last date to be filtered | "202208010900" | _-_ | `"yyyyMMddhhmm"` |
| `variance_per_day` | increase of the variance of the bed elevation per day | 0.001 | 0.0005-0.01 | _m<sup>2</sup>/day_ |

and the advanced ones:

| Parameter | Description | Default value | Suggested range | Units |
|:--|:--|:--:|:--:|:--:|
| `Kalman_memory_days` | time during which previous bathymetries are used | 10.0 | _-_ | _day_ |
| `Kalman_ezbMax` | maximum self-error of the values to be used | no limit | _-_ | _m_ |

No filtered bathymetries are created for dates before `Kalman_start`, but the bathymetries of those dates are used for the following ones, if they are within `Kalman_memory_days`.

Run the code to filter the bathymetries:


```python
ubathy.PerformKalman(pathFldMain)
```

As a result, for each `<date>` between `Kalman_start` and `Kalman_end`, the following files are created in the folder **`output/numerics/bathymetries_Kalman`**:
* `<date>.txt`: One line for each node of `mesh_B.txt`, in the same order, with
>`z-coordinate-bathymetry`, `standard-deviation`
* `<date>_GT.txt` (only if there is Ground Truth): One line for each node of `mesh_B.txt`, in the same order, with
>`z-coordinate-ground-truth`

The values are _`NaN`_ where there are no bathymetries to use. The plots of the filtered bathymetry, its standard deviation and, if there is Ground Truth, the difference between the filtered bathymetry and the Ground Truth, are in the folder **`output/plots/bathymetries_Kalman`**.

## Contact us

If you have any problem, question or comment, please contact us through the [Issues section](https://github.com/Ulises-ICM-UPC/UBathy/issues) instead of by email.

## Contributions

Contributions to this project are welcome. To submit a pull request, please follow these [guidelines](https://github.com/MarcDiethelm/contributing/blob/master/README.md).

## License

`UBathy` is released under the [AGPL-3.0 license](https://github.com/Ulises-ICM-UPC/UBathy/blob/master/LICENSE). If you use `UBathy` in academic work, please cite:

    @Article{rs14236139,
      AUTHOR = {Simarro, Gonzalo and Calvete, Daniel},
      TITLE = {UBathy (v2.0): A Software to Obtain the Bathymetry from Video Imagery},
      JOURNAL = {Remote Sensing},
      VOLUME = {14},
      YEAR = {2022},
      NUMBER = {23},
      ARTICLE-NUMBER = {6139},
      URL = {https://www.mdpi.com/2072-4292/14/23/6139},
      ISSN = {2072-4292},
      DOI = {10.3390/rs14236139}
      }

    @Online{ubathyZenodo, 
      author = {Simarro, Gonzalo and Calvete, Daniel},
      title = {UBathy: A software to obtain the bathymetry from video imagery (version 2.0.0)},
      year = 2022,
      url = {10.5281/zenodo.7360216}
      }
    
    @Online{ulisesbathy, 
      author = {Simarro, Gonzalo and Calvete, Daniel},
      title = {UBathy},
      year = 2022,
      url = {https://github.com/Ulises-ICM-UPC/UBathy}
      }

