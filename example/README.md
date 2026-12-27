# UBathy example

This folder contains the data to test `UBathy`. The same scene, recorded on 1 August 2020, is given in the four types of input that the software accepts. All the videos last about 160 s, with 1.9 frames per second.

## Videos

Each video has its own folder in **`data/videos`**:

| Folder | Type of video | Input | Image size (pixels) | Text files |
|:--|:--:|:--:|:--:|:--|
| `2020080108_obl_mp4_c04` | oblique | video file (`.mp4`) | 1280 x 960 | `*cal.txt`, `*zs.txt` |
| `2020080108_obl_png_c04` | oblique | frames (`.png`) | 1280 x 960 | `*cal.txt`, `*zs.txt` |
| `2020080108_pln_mp4_c03` | planview | video file (`.mp4`) | 201 x 151 | `*crxyz*.txt` |
| `2020080108_pln_png_c03` | planview | frames (`.png`) | 201 x 151 | `*crxyz*.txt` |

- **Oblique videos** are formed from the images of a camera. `*cal.txt` contains the calibration of the camera and `*zs.txt` the level of the water surface.
- **Planview videos** are formed from georeferenced planviews, here with pixels of 2.5 m. `*crxyz*.txt` contains the coordinates of the four corners.

The text `whatever` in the file names shows the parts of the names that can be freely chosen.

## Other files

The folder **`data`** also contains:

- `boundary_xy.txt`: polygon that limits the region where the bathymetry is estimated, a rectangle of 700 m x 400 m.
- `parameters.json`: parameters of the software.
- `videos4dates.json`: videos used to obtain the bathymetry of each date.
- **`ground_truth`**: reference bathymetry (Ground Truth) to be compared with the estimated ones. There is one file `<date>_GT_xyz.txt` for each date, with the `x`, `y` and `z` coordinates of the points. The five files are identical, since all the dates correspond to the same scene.

## Dates

| Date | Videos |
|:--|:--|
| `202008010830` | the four videos |
| `202008010831` | `2020080108_obl_mp4_c04` |
| `202008010832` | `2020080108_obl_png_c04` |
| `202008010833` | `2020080108_pln_mp4_c03` |
| `202008010834` | `2020080108_pln_png_c03` |

The last four dates are fictitious. They are used to compare the results of each type of input and to run the Kalman filter.

## Run the example

From the main folder of the project, execute

```
python example.py
```

or open `example_notebook.ipynb` to run the steps one by one. Two folders are created here:

- **`output`**: bathymetries, before and after the Kalman filter, and their plots, which include the difference with the Ground Truth.
- **`scratch`**: auxiliary files, which can be deleted at the end.

With the parameters of the example (`overwrite = true`), both folders are deleted and created again in each run.

The formats of the files and all the parameters are described in the [main README](../README.md).
