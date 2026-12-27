# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~~~~ by Gonzalo Simarro, Daniel Calvete and Erwin Bergsma ~~~~~~~~~~~~~~~~~
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
import cv2  # type: ignore
import numpy as np  # type: ignore
import os
import scipy as sc  # type: ignore
from scipy import signal  # type: ignore
from scipy.interpolate import griddata  # type: ignore
#
import ulises_ubathy as uli  # type: ignore
#
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~~~~ data ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
grav, extsVids, extsImgs, dGit = sc.constants.g, ['mp4', 'avi', 'mov'], ['jpeg', 'jpg', 'png'], uli.GHLoadDGit()
#
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~~~~ main ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
def Inform_UBathy(pathFldMain, pos):  # 2000-01-01; lm:2026-10-01; lr:2026-10-18
    #
    # '''
    # .- input pathFldMain is a string
    # .- input pos is an integer
    # '''    
    #
    # check; 2000-01-01; lm:2026-10-01; lr:2026-10-18
    if not os.path.isdir(pathFldMain):
        raise RuntimeError("Unexpected condition: folder not found: '{}'".format(pathFldMain))
    if not (isinstance(pos, (int, np.integer)) and not isinstance(pos, (bool, np.bool_)) and pos in (0, 1)):
        raise RuntimeError("Unexpected condition: invalid 'pos' ({}) for '{}': must be 0 or 1".format(pos, pathFldMain))
    #
    # obtain dPar and inform; 2000-10-01; lm:2026-10-01; lr:2026-10-18
    dPar = uli.GHLoadPar(pathFldMain)
    uli.GHInform_2506('UBathy', pathFldMain, dPar, pos, margin=dGit['ind'], sB='', nFill=10)
    #
    return None
#
def CreatePlanviewFrames(pathFldMain, dVideosDNL=None):  # 2000-01-01; lm:2026-12-23; lr:2026-12-23
    #
    # '''
    # .- input pathFldMain is a string
    # .- input dVideosDNL is a dictionary or None
    # '''
    #
    # check; 2000-01-01; lm:2026-01-01; lr:2026-10-20
    if not os.path.isdir(pathFldMain):
        raise RuntimeError("Unexpected condition: folder not found: '{}'".format(pathFldMain))
    #
    # obtain dPar and videos; 2000-01-01; lm:2026-01-01; lr:2026-10-20
    dPar, videos = uli.GHBathyLoadParAndVideos(pathFldMain, dVideosDNL=dVideosDNL)
    #
    # manage overwrite: clean scratch and output; IMP*: only here, since the next steps need them
    if dPar['overwrite']:
        #
        # check data for all videos; IMP*: before deleting anything
        for video in videos:
            pathFldDVid = os.path.join(pathFldMain, 'data', 'videos', video)  # IMP*: nomenclature
            pathFldDFrames = os.path.join(pathFldDVid, 'frames')  # IMP*: nomenclature
            uli.GHBathyIsVideoPlw_2604(pathFldMain, video)  # IMP*: raises RuntimeError if the .txt files are not valid
            hasVideo = uli.GHLookFor0Or1PathVideoOrFail_2601(pathFldDVid, extsVids=extsVids) is not None
            hasFrames = os.path.isdir(pathFldDFrames) and len(os.listdir(pathFldDFrames)) > 0
            if not (hasVideo or hasFrames):
                raise RuntimeError("Unexpected condition: neither video nor frames found at '{}': scratch and output not deleted".format(pathFldDVid))
        #
        # delete scratch and output
        for fld in ['scratch', 'output']:
            uli.RmTreeSure_2604(os.path.join(pathFldMain, fld))
    #
    # load fpsG and ppmG: goal time and space resolutions; 2000-01-01; lm:2026-01-01; lr:2026-10-20
    fpsG, ppmG = dPar['frame_rate'], 1 / dPar['delta_MK']  # ppmG is only for planviews via_planviews=True or isVidPlw=True
    #
    # obtain planview frames for videos; 2000-01-01; lm:2026-01-01; lr:2026-10-20
    for video in videos:
        #
        # obtain isVidPlw; 2000-01-01; lm:2026-01-01; lr:2026-10-20
        isVidPlw = uli.GHBathyIsVideoPlw_2604(pathFldMain, video)  # there is pathFldMain/data/videos/video/*crxyz*.txt; in mp4 or in pngs
        #
        # obtain planviews or equivalent npz files; 2000-01-01; lm:2026-01-01; lr:2026-10-20
        if dPar['via_planviews'] or isVidPlw:
            #
            # inform; 2000-01-01; lm:2026-01-01; lr:2026-10-20
            print("{}{} Extracting planview frames from video {}".format(' '*dGit['ind'], dGit['sB1'], video), flush=True)
            #
            # obtain planviews directly from oblique video, frame by frame: works only on oblique videos (not on oblique frames); 2000-01-01; lm:2026-12-14; lr:2026-12-14; Claude
            isDone = uli.GHBathyObliqueVidToPlwFrames_2612(pathFldMain, video, ppmG, extsVids=extsVids, fps=fpsG, rangeC='close', margin=2.5*dPar['delta_MK'], stamp='millisecond', extImg='png', overwrite=dPar['overwrite'])  # IMP*: same margin as GHBathyVidToPlwFrames_2601
            #
            if not isDone:  # oblique frames given by the user or planview video; 2000-01-01; lm:2026-12-14; lr:2026-12-14; Claude
                #
                # obtain frames: works on videos; 2000-01-01; lm:2026-01-01; lr:2026-10-20
                uli.GHBathyVidToFrames_2601(pathFldMain, video, extsVids=extsVids, fps=fpsG, stamp='millisecond', extImg='png', overwrite=dPar['overwrite'])
                #
                # obtain planviews: works only on oblique; 2000-01-01; lm:2026-01-01; lr:2026-10-20
                uli.GHBathyVidToPlwFrames_2601(pathFldMain, video, ppmG, rangeC='close', margin=2.5*dPar['delta_MK'], overwrite=dPar['overwrite'])  # IMP*: delta_MK since it is works only for oblique and via_planviews=True
            #
            # resize planviews: works only on those that do not come from oblique; does not change the domain; 2000-01-01; lm:2026-01-01; lr:2026-10-20
            uli.GHBathyVidToResizedPlwFrames_2601(pathFldMain, video, ppmG)
            #
            # resample planviews: works only on those that do not come from video; 2000-01-01; lm:2026-01-01; lr:2026-10-20
            uli.GHBathyVidToResampledPlwFrames_2601(pathFldMain, video, fpsG)
            #
            # obtain fps, ppm, skip and inform; 2000-01-01; lm:2026-11-27; lr:2026-11-27
            pathFldPlwFrames = uli.GHBathyVidToPathFldFrames_2602(pathFldMain, video)
            fps, ppm = uli.GHBathyPathFldPlwFramesToFpsPpm_2601(pathFldPlwFrames)
            if fps is None or ppm is None:
                print("\033[F\033[K{}{} Video {} unsuccessfully processed: insufficient planview frames extracted {}".format(' '*dGit['ind'], dGit['sB1'], video, dGit['sWO']), flush=True)
            else:
                fpsH = fps if np.isclose(fpsG, 0, atol=1.e-6) else fpsG  # IMP*: for information only
                sFps = {True: dGit['sOK'], False: dGit['sWO']}[0.80 * fpsH <= fps <= 1.25 * fpsH]
                sPpm = {True: dGit['sOK'], False: dGit['sWO']}[0.80 * ppmG <= ppm <= 1.25 * ppmG]
                if uli.IsFldModified_2506(pathFldPlwFrames):
                    print("\033[F\033[K{}{} Video {} successfully processed: {} planview frames extracted at {:.4f} fps {} (goal = {:.4f}) and {:.4f} ppm {} (goal = {:.4f})".format(' '*dGit['ind'], dGit['sB1'], video, len(os.listdir(pathFldPlwFrames)), fps, sFps, fpsH, ppm, sPpm, ppmG), flush=True)
                else:
                    print("\033[F\033[K{}{} Video {} was already processed: {} planview frames found at {:.4f} fps {} (goal = {:.4f}) and {:.4f} ppm {} (goal = {:.4f})".format(' '*dGit['ind'], dGit['sB1'], video, len(os.listdir(pathFldPlwFrames)), fps, sFps, fpsH, ppm, sPpm, ppmG), flush=True)
        #
        else:  # oblique; WATCH OUT: includes creating mesh_M in spite of the name of this function (CreatePlanviewFrames)
            #
            # inform; 2000-01-01; lm:2026-01-01; lr:2026-10-20
            print("{}{} Creating mesh_M (mode-decomposition mesh) for video {}".format(' '*dGit['ind'], dGit['sB1'], video), flush=True)
            #
            # obtain mesh_M; 2000-01-01; lm:2026-01-01; lr:2026-10-20
            pathScrNpz = os.path.join(pathFldMain, 'scratch', 'numerics', video, 'mesh_M.npz')  # IMP*: nomenclature
            if os.path.isfile(pathScrNpz) and not dPar['overwrite']:  # 2000-01-01; lm:2026-01-01; lr:2026-10-20
                print("\033[F\033[K{}{} Mesh_M (mode-decomposition mesh) for video {} was already available: {} points {}".format(' '*dGit['ind'], dGit['sB1'], video, len(np.load(pathScrNpz)['cs']), dGit['sOK']), flush=True)
            else:
                #
                # obtain xsTMP and ysTMP; 2000-01-01; lm:2026-01-01; lr:2026-10-20
                xsBoun, ysBoun, dBoun = uli.GHBathyLoadBounTxt(pathFldMain)
                xsM0, ysM0 = uli.PolylineToInnerHexagonalMesh_2506(dBoun, dPar['delta_M'], margin=2.5*max(dPar['delta_K'], dPar['delta_M']))  # IMP*: margin; hexagonal
                #
                # obtain csM, rsM, xsM, ysM and ztsM; 2000-01-01; lm:2026-01-01; lr:2026-10-20
                csM, rsM, xsM, ysM, ztsM = uli.GHBathyBFMeshMAux_2603(pathFldMain, video, xsM0, ysM0, dPar['delta_M'])  # looks in data
                if all(item is not None for item in [csM, rsM, xsM, ysM, ztsM]):
                    #
                    # write pathScrNpz; 2000-01-01; lm:2026-01-01; lr:2026-10-20
                    os.makedirs(os.path.dirname(pathScrNpz), exist_ok=True)
                    np.savez(pathScrNpz, cs=csM, rs=rsM, xs=xsM, ys=ysM, zts=ztsM)
                    print("\033[F\033[K{}{} Mesh_M (mode-decomposition mesh) for video {} successfully generated: {} points {}".format(' '*dGit['ind'], dGit['sB1'], video, len(csM), dGit['sOK']), flush=True)
                    #
                    # write pathScrJpg; 2000-01-01; lm:2026-01-01; lr:2026-10-20
                    if dPar['generate_scratch_plots']:
                        pathScrJpg = os.path.join(pathFldMain, 'scratch', 'plots', video, 'mesh_M.jpg')  # IMP*: nomenclature
                        uli.GHBathyPlotMesh(pathScrJpg, xsM, ysM, dGit['fs'], dGit['fs'], dGit['fontsize'], dpi=dGit['dpiLQ'], xsBoun=xsBoun, ysBoun=ysBoun)
                else:  # 2000-01-01; lm:2026-01-01; lr:2026-10-20
                    print("\033[F\033[K{}{} Mesh_M (mode-decomposition mesh) for video {} was not generated {}".format(' '*dGit['ind'], dGit['sB1'], video, dGit['sWO']), flush=True)
                    continue
            #
            # load mesh_M; 2000-01-01; lm:2026-01-01; lr:2026-10-20
            dataTMP = np.load(pathScrNpz)  # mesh_M
            csM, rsM, xsM, ysM, ztsM = dataTMP['cs'], dataTMP['rs'], dataTMP['xs'], dataTMP['ys'], dataTMP['zts']
            #
            # inform; 2000-01-01; lm:2026-01-01; lr:2026-10-20
            print("{}{} Extracting oblique frames from video {}".format(' '*dGit['ind'], dGit['sB1'], video), flush=True)
            #
            # obtain frames: works on videos; 2000-01-01; lm:2026-01-01; lr:2026-10-20
            uli.GHBathyVidToFrames_2601(pathFldMain, video, extsVids=extsVids, fps=fpsG, stamp='millisecond', extImg='png', overwrite=dPar['overwrite'])
            #
            # resample planviews: works only on those that do not come from video; 2000-01-01; lm:2026-01-01; lr:2026-10-20
            uli.GHBathyVidToResampledPlwFrames_2601(pathFldMain, video, fpsG)
            #
            # save npz-files in frames folder; 2000-01-01; lm:2026-11-27; lr:2026-11-27
            pathFldPlwFrames = uli.GHBathyVidToPathFldFrames_2602(pathFldMain, video)
            if len(os.listdir(pathFldPlwFrames)) == 0:
                print("\033[F\033[K{}{} Video {} unsuccessfully processed: no frames extracted {}".format(' '*dGit['ind'], dGit['sB1'], video, dGit['sWO']), flush=True)
                continue
            for fn in [item for item in os.listdir(pathFldPlwFrames) if item.endswith('.png')]:
                c1s = cv2.imread(os.path.join(pathFldPlwFrames, fn))[rsM, csM, 1] / 255.  # IMP*: green channel
                pathScrNpz = os.path.join(pathFldMain, 'scratch', 'videos', video, 'frames', '{}.npz'.format(os.path.splitext(fn)[0]))  # IMP*: nomenclature
                os.makedirs(os.path.dirname(pathScrNpz), exist_ok=True)
                np.savez(pathScrNpz, c1s=c1s)
                if pathFldPlwFrames == os.path.dirname(pathScrNpz):
                    os.remove(os.path.join(pathFldPlwFrames, fn))  # IMP*
            #
            # inform; 2000-01-01; lm:2026-01-01; lr:2026-10-20
            if uli.IsFldModified_2506(pathFldPlwFrames):
                print("\033[F\033[K{}{} Video {} successfully processed: {} npz files extracted".format(' '*dGit['ind'], dGit['sB1'], video, len(os.listdir(pathFldPlwFrames))), flush=True)
            else:
                print("\033[F\033[K{}{} Video {} was already processed: {} npz files found".format(' '*dGit['ind'], dGit['sB1'], video, len(os.listdir(pathFldPlwFrames))), flush=True)
    #
    return None
#
def CreateMeshes(pathFldMain, dVideosDNL=None):  # 2000-01-01; lm:2026-01-01; lr:2026-10-21
    #
    # '''
    # .- input pathFldMain is a string
    # .- input dVideosDNL is a dictionary or None
    # '''    
    #
    # check; 2000-01-01; lm:2026-01-01; lr:2026-10-21
    if not os.path.isdir(pathFldMain):
        raise RuntimeError("Unexpected condition: folder not found: '{}'".format(pathFldMain))
    #
    # obtain dPar and videos; 2000-01-01; lm:2026-01-01; lr:2026-10-21
    dPar, videos = uli.GHBathyLoadParAndVideos(pathFldMain, dVideosDNL=dVideosDNL)
    #
    # obtain xsBoun, ysBoun and dBoun; 2000-01-01; lm:2026-01-01; lr:2026-10-21
    xsBoun, ysBoun, dBoun = uli.GHBathyLoadBounTxt(pathFldMain)
    #
    # create and write mesh_MK, mesh_M and mesh_K for each video; 2000-01-01; lm:2026-01-01; lr:2026-10-21
    for video in videos:
        #
        # obtain isVidPlw; 2000-01-01; lm:2026-01-01; lr:2026-10-21
        isVidPlw = uli.GHBathyIsVideoPlw_2604(pathFldMain, video)
        #
        if dPar['via_planviews'] or isVidPlw:
            #
            # obtain pathPCRXYZTxt; 2000-01-01; lm:2026-01-01; lr:2026-10-21
            pathFldPlwFrames = uli.GHBathyVidToPathFldFrames_2602(pathFldMain, video)  # IMP*: prioritizes scratch over data
            pathPCRXYZTxt = uli.GHBathyPathFldFramesToPathsTxts_2602(pathFldPlwFrames)[0]  # is not None
            #
            # obtain csPlw, rsPlw, xsPlw, ysPlw, zsPlw and ACR2XYPlw; 2000-01-01; lm:2026-01-01; lr:2026-10-21
            csPlw, rsPlw, xsPlw, ysPlw, zsPlw = uli.ReadPCRXYZTxt_2602(pathPCRXYZTxt)
            ACR2XYPlw = uli.FindAffineA01_2504(csPlw, rsPlw, xsPlw, ysPlw)
            #
            # obtain and write mesh_MK; 2000-01-01; lm:2026-01-01; lr:2026-10-21
            print("{}{} Creating mesh_MK (mode-decomposition and wavenumber mesh) for video {}".format(' '*dGit['ind'], dGit['sB1'], video), flush=True)
            pathScrNpz = os.path.join(pathFldMain, 'scratch', 'numerics', video, 'mesh_MK.npz')  # IMP*: nomenclature
            if os.path.isfile(pathScrNpz) and not dPar['overwrite']:  # 2000-01-01; lm:2026-01-01; lr:2026-10-21
                print("\033[F\033[K{}{} Mesh_MK (mode-decomposition and wavenumber mesh) for video {} was already available: {} points {}".format(' '*dGit['ind'], dGit['sB1'], video, len(np.load(pathScrNpz)['cs']), dGit['sOK']), flush=True)
            else:
                #
                # obtain initial csM, rsM, xsM, ysM and ztsM; 2000-01-01; lm:2026-01-01; lr:2026-10-21
                mcsMK, mrsMK = np.meshgrid(np.arange(min(csPlw), max(csPlw)+1), np.arange(min(rsPlw), max(rsPlw)+1))
                csMK, rsMK = [np.reshape(item, -1) for item in [mcsMK, mrsMK]]
                (xsMK, ysMK), ztsMK = uli.ApplyAffineA01_2504(ACR2XYPlw, csMK, rsMK), np.mean(zsPlw) * np.ones(csMK.shape)
                #
                # write pathScrNpz and pathScrTxt;2000-01-01; lm:2026-01-01; lr:2026-10-21
                os.makedirs(os.path.dirname(pathScrNpz), exist_ok=True)
                np.savez(pathScrNpz, cs=csMK, rs=rsMK, xs=xsMK, ys=ysMK, zts=ztsMK)  # IMP*: nomenclature
                #
                # write pathScrJpg; 2000-01-01; lm:2026-01-01; lr:2026-10-21
                if dPar['generate_scratch_plots']:
                    pathScrJpgMK = os.path.join(pathFldMain, 'scratch', 'plots', video, 'mesh_MK.jpg')  # IMP*: nomenclature
                    uli.GHBathyPlotMesh(pathScrJpgMK, xsMK, ysMK, dGit['fs'], dGit['fs'], dGit['fontsize'], dpi=dGit['dpiLQ'], xsBoun=xsBoun, ysBoun=ysBoun)
                #
                # inform
                print("\033[F\033[K{}{} Mesh_MK (mode-decomposition and wavenumber mesh) for video {} successfully generated: {} points {}".format(' '*dGit['ind'], dGit['sB1'], video, len(csMK), dGit['sOK']), flush=True)
            #
        else:  # oblique
            #
            # create and write mesh_K; within the bathymetry boundary and within the mesh_M; 2000-01-01; lm:2026-01-01; lr:2026-10-21
            print("{}{} Creating mesh_K (wavenumber mesh) for video {}".format(' '*dGit['ind'], dGit['sB1'], video), flush=True)
            pathScrNpzK = os.path.join(pathFldMain, 'scratch', 'numerics', video, 'mesh_K.npz')  # IMP*: nomenclature
            if os.path.isfile(pathScrNpzK) and not dPar['overwrite']:  # 2000-01-01; lm:2026-01-01; lr:2026-10-21
                print("\033[F\033[K{}{} Mesh_K (wavenumber mesh) for video {} was already available: {} points {}".format(' '*dGit['ind'], dGit['sB1'], video, len(np.load(pathScrNpzK)['xs']), dGit['sOK']), flush=True)
            else:
                #
                # load dBounM; 2000-01-01; lm:2026-01-01; lr:2026-10-21
                pathScrNpzM = os.path.join(pathFldMain, 'scratch', 'numerics', video, 'mesh_M.npz')
                if not os.path.isfile(pathScrNpzM):
                    raise RuntimeError("Unexpected condition: mesh_M.npz not found: '{}'".format(pathScrNpzM))
                dataTMP = np.load(pathScrNpzM)  # IMP*: nomenclature
                xsM, ysM, ztsM = dataTMP['xs'], dataTMP['ys'], dataTMP['zts']
                xsH, ysH = uli.CloudOfPointsToConvexHull_2602(xsM, ysM)
                dBounM = {'xs': xsH, 'ys': ysH}
                #
                # obtain mesh_K; 2000-01-01; lm:2026-01-01; lr:2026-10-21
                xsK, ysK = uli.PolylineToInnerSquaredMesh_2506(dBounM, dPar['delta_K'])  # IMP*: no margin; inner and squared
                ztsK = np.mean(ztsM) * np.ones(xsK.shape)
                #
                # write pathScrNpzK; 2000-01-01; lm:2026-01-01; lr:2026-10-21
                os.makedirs(os.path.dirname(pathScrNpzK), exist_ok=True)
                np.savez(pathScrNpzK, xs=xsK, ys=ysK, zts=ztsK)  # IMP*: nomenclature
                #
                # write pathScrJpgK; 2000-01-01; lm:2026-01-01; lr:2026-10-21
                if dPar['generate_scratch_plots']:
                    pathScrJpgK = os.path.join(pathFldMain, 'scratch', 'plots', video, 'mesh_K.jpg')  # IMP*: nomenclature
                    uli.GHBathyPlotMesh(pathScrJpgK, xsK, ysK, dGit['fs'], dGit['fs'], dGit['fontsize'], dpi=dGit['dpiLQ'], xsBoun=xsBoun, ysBoun=ysBoun)
                #
                # inform
                print("\033[F\033[K{}{} Mesh_K (wavenumber mesh) for video {} successfully created: {} points {}".format(' '*dGit['ind'], dGit['sB1'], video, len(xsK), dGit['sOK']), flush=True)
    #
    # create and write mesh_B; 2000-01-01; lm:2026-01-01; lr:2026-10-21
    print("{}{} Creating mesh_B (bathymetry mesh)".format(' '*dGit['ind'], dGit['sB1']), flush=True)
    pathOutTxt = os.path.join(pathFldMain, 'output', 'numerics', 'mesh_B.txt')  # IMP*: nomenclature
    if os.path.isfile(pathOutTxt) and not dPar['overwrite']:  # 2000-01-01; lm:2026-01-01; lr:2026-10-21
        nOfPoints = len(np.loadtxt(pathOutTxt, usecols=range(2), dtype=float, ndmin=2)[:, 0])
        print("\033[F\033[K{}{} Mesh_B (bathymetry mesh) was already available: {} points {}".format(' '*dGit['ind'], dGit['sB1'], nOfPoints, dGit['sOK']), flush=True)
    else:
        #
        # obtain xsB and ysB; squared; 2000-01-01; lm:2026-01-01; lr:2026-10-21
        xsB, ysB = uli.PolylineToInnerSquaredMesh_2506(dBoun, dPar['delta_B'], margin=0.)  # IMP*: no margin: inner and squared
        #
        # write pathOutTxt; 2000-01-01; lm:2026-01-01; lr:2026-10-21
        os.makedirs(os.path.dirname(pathOutTxt), exist_ok=True)
        with open(pathOutTxt, 'w') as fileout:
            for posB in range(len(xsB)):
                fileout.write('{:15.3f} {:15.3f}\n'.format(xsB[posB], ysB[posB]))  # IMP*: format
        #
        # write pathOutPng; 2000-01-01; lm:2026-01-01; lr:2026-10-21
        pathOutPngB = os.path.join(pathFldMain, 'output', 'plots', 'mesh_B.png')  # IMP*: nomenclature
        uli.GHBathyPlotMesh(pathOutPngB, xsB, ysB, dGit['fs'], dGit['fs'], dGit['fontsize'], dpi=dGit['dpiHQ'], xsBoun=xsBoun, ysBoun=ysBoun)
        #
        # inform; 2000-01-01; lm:2026-01-01; lr:2026-10-21
        print("\033[F\033[K{}{} Mesh_B (bathymetry mesh) successfully created: {} points {}".format(' '*dGit['ind'], dGit['sB1'], len(xsB), dGit['sOK']), flush=True)
    #
    return None
#
def ObtainWAndModes(pathFldMain, dVideosDNL=None):  # 2000-01-01; lm:2026-02-02; lr:2026-12-02
    #
    # '''
    # .- input pathFldMain is a string
    # .- input dVideosDNL is a dictionary or None
    # '''    
    #
    # check; 2000-01-01; lm:2026-01-01; lr:2026-10-22
    if not os.path.isdir(pathFldMain):
        raise RuntimeError("Unexpected condition: folder not found: '{}'".format(pathFldMain))
    #
    # obtain dPar and videos; 2000-01-01; lm:2026-01-01; lr:2026-10-22
    dPar, videos = uli.GHBathyLoadParAndVideos(pathFldMain, dVideosDNL=dVideosDNL)
    #
    # obtain w and modes for each video; 2000-01-01; lm:2026-01-01; lr:2026-10-22
    for video in videos:
        #
        # inform; 2000-01-01; lm:2026-01-01; lr:2026-10-22
        print("{}{} Computing mode-decomposition for video {}".format(' '*dGit['ind'], dGit['sB1'], video), flush=True)
        #
        # manage overwrite; 2000-01-01; lm:2026-01-01; lr:2026-10-22
        pathFldM = os.path.join(pathFldMain, 'scratch', 'numerics', video, 'modes')
        if os.path.isdir(pathFldM) and not dPar['overwrite']:
            print("\033[F\033[K{}{} Mode-decomposition for video {} was already available: {} files found {}".format(' '*dGit['ind'], dGit['sB1'], video, len(os.listdir(pathFldM)), dGit['sOK']), flush=True)
            continue
        if dPar['overwrite']:  # clean scratch/numerics and scratch/plots
            for pathFldTMP in [pathFldM, os.path.join(pathFldMain, 'scratch', 'plots', video, 'modes')]:
                uli.CleanAFld_2504(pathFldTMP)  # works also if pathFldTMP does not exist
        #
        # load pathFldFrames and fnsFrames; 2000-01-01; lm:2026-01-01; lr:2026-10-22
        pathFldFrames = uli.GHBathyVidToPathFldFrames_2602(pathFldMain, video)  # IMP*: prioritizes scratch over data
        fnsFrames = sorted([item for item in os.listdir(pathFldFrames) if os.path.splitext(item)[1][1:].lower() in ['png', 'npz']])  # IMP*: sorted
        if len(fnsFrames) < 2:  # WATCH OUT: epsilon
            print("\033[F\033[K{}{} Video {} cannot be processed: duration too short {}".format(' '*dGit['ind'], dGit['sB1'], video, dGit['sWO']), flush=True)
            continue
        #
        # load ts in seconds; frames can start at any time; 2000-01-01; lm:2026-01-01; lr:2026-10-22
        ts = np.asarray([uli.GHBathyPlwFnToSecond_2602(item) for item in fnsFrames])  # IMP*: fnsFrames is sorted
        dtsMean = np.mean(np.diff(ts))
        ts = dtsMean * np.arange(len(ts))  # VERY IMP*: we assume quasi-uniformity; ts starts at 0
        #
        # load cs and rs for mesh-modes; 2000-01-01; lm:2026-01-01; lr:2026-10-22
        pathM, pathMK = [os.path.join(pathFldMain, 'scratch', 'numerics', video, 'mesh_{}.npz'.format(item)) for item in ['M', 'MK']]
        pathTMP = pathM if os.path.isfile(pathM) else pathMK  # IMP*: prioritizes pathM
        dataTMP = np.load(pathTMP)
        csM, rsM, xsM, ysM = [dataTMP[item] for item in ['cs', 'rs', 'xs', 'ys']]
        if not (np.allclose(csM, np.round(csM)) and np.allclose(rsM, np.round(rsM))):
            raise RuntimeError("Unexpected condition: csM and rsM must be integers")
        csM, rsM = [np.round(item).astype(int) for item in [csM, rsM]]
        #
        # obtain nWtMax, nDtHilbert and nEx; 2000-01-01; lm:2026-01-01; lr:2026-10-22
        wtMax, dtHilbert = np.max(np.asarray(dPar['time_windows'])), dPar['max_period']  # IMP*: dtHilbert used to be 10
        nWtMax, nDtHilbert = [int(item / dtsMean) + 1 for item in [wtMax, dtHilbert]]
        nEx = nWtMax + 2 * nDtHilbert  # Ex = "Extended" for Hilbert
        if nEx > len(ts):
            print("\033[F\033[K{}{} Video {} cannot be processed: too short for the selected parameters {}".format(' '*dGit['ind'], dGit['sB1'], video, dGit['sWO']), flush=True)
            continue
        #
        # obtain nStep; 2000-01-01; lm:2026-01-01; lr:2026-10-22
        nStep = max(1, int(dPar['time_step'] / dtsMean))
        #
        # run through the video; 2000-01-01; lm:2026-01-01; lr:2026-10-22
        for posT in range(0, len(ts), nStep):  # IMP*: nStep can be larger than len(ts)
            #
            # skip and inform; 2000-01-01; lm:2026-01-01; lr:2026-10-22
            if not (0 <= posT <= len(ts)-nEx):  # IMP*
                continue
            print("{}{} Decomposition of subvideos starting at t = {:.2f} s".format(' '*2*dGit['ind'], dGit['sB2'], ts[posT+nDtHilbert]), flush=False)  # IMP*: +nDtHilbert
            #
            # obtain XForTBallEx and maskP; 2000-01-01; lm:2026-01-01; lr:2026-10-22
            XForTBallEx, maskP = np.zeros((len(csM), nEx)), np.ones(len(csM), dtype=bool)  # Ex = "Extended" for Hilbert
            for posH in range(nEx):
                posG = posT + posH  # IMP*: posT is the start of the extended subvideo; max value is len(ts)-nEx + nEx-1 = len(ts)-1
                if fnsFrames[posG].lower().endswith('.png'):  # IMP*: png
                    XForTBallEx[:, posH] = cv2.imread(os.path.join(pathFldFrames, fnsFrames[posG]))[rsM, csM, 1] / 255.  # WATCH OUT: load green channel
                    maskP = maskP & (XForTBallEx[:, posH] > 0)  # planviews are black outside the domain
                else:  # .npz
                    XForTBallEx[:, posH] = np.load(os.path.join(pathFldFrames, fnsFrames[posG]))['c1s']  # IMP*: c1s
            #
            # obtain XForTBallExMasked; 2000-01-01; lm:2026-01-01; lr:2026-10-22
            if np.sum(maskP) == 0:
                print("{}{} No information to be processed {}".format(' '*3*dGit['ind'], dGit['sB3'], dGit['sWO']), flush=False)
                continue
            XForTBallExMasked = XForTBallEx[maskP, :]  # IMP*
            #
            # obtain XForTBallExHilbert: RPCA + Hilbert; 2000-01-01; lm:2026-01-01; lr:2026-10-22
            if dPar['candes_iterations'] > 0:
                LTMP, STMP = uli.X2LSByRPCA_IALMFast_2604(XForTBallExMasked, max_iter=dPar['candes_iterations'])
                if LTMP is not None and STMP is not None:
                    XForTBallExMasked = LTMP
            XForTBallExHilbertMasked = signal.hilbert(XForTBallExMasked)
            #
            # obtain XForTBallHilbertMasked: crop extensions; 2000-01-01; lm:2026-01-01; lr:2026-10-22
            XForTBallHilbertMasked = XForTBallExHilbertMasked[:, nDtHilbert:-nDtHilbert]
            if not np.all(np.isfinite(XForTBallHilbertMasked)):
                print("{}{} Cannot be processed {}".format(' '*3*dGit['ind'], dGit['sB3'], dGit['sWO']), flush=False)
                continue
            #
            # obtain fnOut0 and initialize TsNpz, wsNpz, varsNpz, phasessNpz and amplitudessNpz; 2000-01-01; lm:2026-01-01; lr:2026-10-22
            fnOut0 = 't{}'.format(str('{:.2f}'.format(ts[posT+nDtHilbert])).zfill(8))  # IMP*: +nDtHilbert
            TsNpz, wsNpz, varsNpz, phasessNpz, amplitudessNpz = [[] for _ in range(5)]
            #
            # perform decompositions for all 'time_windows'; 2000-01-01; lm:2026-01-01; lr:2026-10-22
            nOfModesForT = 0
            for wt in dPar['time_windows']:
                #
                # inform; 2000-01-01; lm:2026-01-01; lr:2026-10-22
                print("{}{} Decomposition of subvideo from t = {:.1f} s to t = {:.1f} s".format(' '*3*dGit['ind'], dGit['sB3'], ts[posT+nDtHilbert], ts[posT+nDtHilbert] + wt), flush=False)  # IMP*: +nDtHilbert
                #
                # obtain posWt and XForTBallHilbertWtMasked; 2000-01-01; lm:2026-01-01; lr:2026-10-22
                posWt = max(1, min(int(wt/dtsMean), XForTBallHilbertMasked.shape[1]))
                XForTBallHilbertWtMasked = XForTBallHilbertMasked[:, :posWt]
                #
                # update TsNpz, wsNpz, varsNpz, phasessNpz and amplitudessNpz; 2000-01-01; lm:2026-01-01; lr:2026-10-22
                nOfModes = 0
                for decomposition_method in dPar['decomposition_methods']:
                    if decomposition_method == 'DMD':
                        Ts, phasessMasked, amplitudessMasked, vars = uli.X2DMD_2601(XForTBallHilbertWtMasked, dPar['decomposition_rank'], dtsMean, dPar['min_period'], dPar['max_period'], dPar['decomposition_variance'])  # IMP*: decomposition_variance
                    elif decomposition_method == 'HMD':
                        Ts, phasessMasked, amplitudessMasked, vars = uli.X2HDN_2601(XForTBallHilbertWtMasked, dtsMean, dPar['min_period'], dPar['max_period'], dPar['decomposition_variance'], rankmax=dPar['decomposition_rank'])  # IMP*: decomposition_variance
                    elif decomposition_method == 'EOF':
                        Ts, phasessMasked, amplitudessMasked, vars = uli.X2EOF_2603(XForTBallHilbertWtMasked, dtsMean, dPar['min_period'], dPar['max_period'], dPar['decomposition_variance'], frmax=dPar['max_wstd_over_w'], rankmax=dPar['decomposition_rank'])  # IMP*: decomposition_variance
                    else:
                        raise RuntimeError("Unexpected condition: 'decomposition_methods' in parameters.json must be 'DMD', 'HMD' or 'EOF'")
                    for posMode in range(len(Ts)):
                        phases, amplitudes = [np.zeros(csM.shape) for _ in range(2)]
                        phases[maskP], amplitudes[maskP] = phasessMasked[posMode], amplitudessMasked[posMode]
                        T, w, var = Ts[posMode], 2 * np.pi / Ts[posMode], vars[posMode]
                        TsNpz.append(T); wsNpz.append(w); varsNpz.append(var); phasessNpz.append(phases); amplitudessNpz.append(amplitudes)  # IMP*: [posMode]
                        nOfModes += 1
                #
                # update nOfModesForT and inform; 2000-01-01; lm:2026-01-01; lr:2026-10-22
                nOfModesForT += nOfModes
                print("\033[F\033[K{}{} Subvideo from t = {:.1f} s to t = {:.1f} s processed: {} modes saved {}".format(' '*3*dGit['ind'], dGit['sB3'], ts[posT+nDtHilbert], ts[posT+nDtHilbert]+wt, nOfModes, dGit['sOK']), flush=False)  # IMP*: +nDtHilbert
            #
            # skip; 2000-01-01; lm:2026-01-01; lr:2026-10-22
            if nOfModesForT == 0:
                continue
            #
            # write pathScrNpz; 2000-01-01; lm:2026-01-01; lr:2026-10-22
            TsNpz, wsNpz, varsNpz, phasessNpz, amplitudessNpz = [np.asarray(item, dtype=float) for item in [TsNpz, wsNpz, varsNpz, phasessNpz, amplitudessNpz]]
            pathScrNpz = os.path.join(pathFldMain, 'scratch', 'numerics', video, 'modes', '{}.npz'.format(fnOut0))  # IMP*: nomenclature
            os.makedirs(os.path.dirname(pathScrNpz), exist_ok=True)
            np.savez(pathScrNpz, Ts=TsNpz, ws=wsNpz, phasess=phasessNpz)  # IMP*: nomenclature
            #
            # write pathScrJpg; 2000-01-01; lm:2026-01-01; lr:2026-10-22
            if dPar['generate_scratch_plots']:
                for posMode in range(len(TsNpz)):
                    T, phases, amplitudes = TsNpz[posMode], phasessNpz[posMode], amplitudessNpz[posMode]
                    pathScrJpg = os.path.join(pathFldMain, 'scratch', 'plots', video, 'modes', '{}_{}.jpg'.format(fnOut0, str(posMode).zfill(6)))
                    uli.GHBathyPlotModes(pathScrJpg, xsM, ysM, phases, amplitudes, T, dGit['fs'], dGit['fs'], dGit['fontsize'], dpi=dGit['dpiLQ'])
    #
    # clean; 2000-01-01; lm:2026-02-02; lr:2026-12-02
    try:
        uli.GHBathyClean_2603(pathFldMain, cleanScratch=False, cleanVideosInData=dPar['clean_videos_in_data'])
    except Exception:
        pass
    #
    return None
#
def ObtainK(pathFldMain, dVideosDNL=None):  # 2000-01-01; lm:2026-02-02; lr:2026-12-02
    #
    # '''
    # .- input pathFldMain is a string
    # .- input dVideosDNL is a dictionary or None
    # '''    
    #
    # check; 2000-01-01; lm:2026-01-01; lr:2026-11-05
    if not os.path.isdir(pathFldMain):
        raise RuntimeError("Unexpected condition: folder not found: '{}'".format(pathFldMain))
    #
    # obtain dPar and videos; 2000-01-01; lm:2026-01-01; lr:2026-11-05
    dPar, videos = uli.GHBathyLoadParAndVideos(pathFldMain, dVideosDNL=dVideosDNL)
    #
    # obtain wavenumbers for each video; 2000-01-01; lm:2026-01-01; lr:2026-11-05
    for video in videos:
        #
        # inform; 2000-01-01; lm:2026-01-01; lr:2026-11-05
        print("{}{} Computing wavenumber fields for video {}".format(' '*dGit['ind'], dGit['sB1'], video), flush=True)
        #
        # obtain pathFldM and skip; 2000-01-01; lm:2026-01-01; lr:2026-11-05
        pathFldM = os.path.join(pathFldMain, 'scratch', 'numerics', video, 'modes')
        if not os.path.isdir(pathFldM) or len(os.listdir(pathFldM)) == 0:
            print("\033[F\033[K{}{} No modes available for video {} {}".format(' '*dGit['ind'], dGit['sB1'], video, dGit['sWO']), flush=True)
            continue
        #
        # manage overwrite; 2000-01-01; lm:2026-01-01; lr:2026-11-05
        pathFldK = os.path.join(pathFldMain, 'scratch', 'numerics', video, 'wavenumbers')
        if os.path.isdir(pathFldK) and len(os.listdir(pathFldK)) == len(os.listdir(pathFldM)) and not dPar['overwrite']:  # soft check, enough
            print("\033[F\033[K{}{} Wavenumber fields for video {} were already available: {} files found {}".format(' '*dGit['ind'], dGit['sB1'], video, len(os.listdir(pathFldK)), dGit['sOK']), flush=True)
            continue
        if dPar['overwrite']:  # clean scratch/numerics and scratch/plots
            for pathFldTMP in [pathFldK, os.path.join(pathFldMain, 'scratch', 'plots', video, 'wavenumbers')]:
                uli.CleanAFld_2504(pathFldTMP)  # works also if pathFldTMP does not exist
        #
        # obtain meshes; 2000-01-01; lm:2026-01-01; lr:2026-11-05
        pathM, pathK, pathMK = [os.path.join(pathFldMain, 'scratch', 'numerics', video, 'mesh_{}.npz'.format(item)) for item in ['M', 'K', 'MK']]
        if os.path.exists(pathMK):  # via planviews; 2000-01-01; lm:2026-01-01; lr:2026-11-05
            # load mesh_MK, which is mesh_M and mesh_K
            dataTMP = np.load(pathMK)
            csM, rsM, xsM, ysM = [dataTMP[item] for item in ['cs', 'rs', 'xs', 'ys']]
            csM, rsM = [np.round(item).astype(int) for item in [csM, rsM]]
            ncM, nrM = [int(np.ptp(item)) + 1 for item in [csM, rsM]]
            csK, rsK, xsK, ysK, ztsK = [dataTMP[item] for item in ['cs', 'rs', 'xs', 'ys', 'zts']]
            csK, rsK = [np.round(item).astype(int) for item in [csK, rsK]]
            # obtain ppmM
            csMC, rsMC, xsMC, ysMC = uli.GHBathyMeshMToCorners_2604(csM, rsM, xsM, ysM)
            ppmM = uli.PCRXYToPpm_2602(csMC, rsMC, xsMC, ysMC, doCheck=True)  # IMP*: doCheck=True
        else:  # 2000-01-01; lm:2026-01-01; lr:2026-11-05
            # load mesh_M
            dataTMP = np.load(pathM)
            xsM, ysM = [dataTMP[item] for item in ['xs', 'ys']]
            # load mesh_K
            dataTMP = np.load(pathK)
            xsK, ysK, ztsK = [dataTMP[item] for item in ['xs', 'ys', 'zts']]
        #
        # obtain ks for each mode; 2000-01-01; lm:2026-01-01; lr:2026-11-05
        fnsNpzMs = sorted(os.listdir(pathFldM))
        for fnNpzM in fnsNpzMs:
            #
            # obtain fnNpzMWE and inform; 2000-01-01; lm:2026-01-01; lr:2026-11-05
            fnNpzMWE = os.path.splitext(fnNpzM)[0]
            print("{}{} Computing wavenumber field for modes at {}".format(' '*2*dGit['ind'], dGit['sB2'], fnNpzMWE), flush=False)
            #
            # obtain pathOutNpz and manage overwrite; 2000-01-01; lm:2026-01-01; lr:2026-11-05
            pathOutNpz = os.path.join(pathFldMain, 'scratch', 'numerics', video, 'wavenumbers', fnNpzM)  # IMP*: nomenclature
            if os.path.isfile(pathOutNpz) and not dPar['overwrite']:
                print("\033[F\033[K{}{} Wavenumber field for modes at {} was already available {}".format(' '*2*dGit['ind'], dGit['sB2'], fnNpzMWE, dGit['sOK']), flush=False)
                continue
            #
            # read T, w, phases; 2000-01-01; lm:2026-01-01; lr:2026-11-05
            dataTMP = np.load(os.path.join(pathFldMain, 'scratch', 'numerics', video, 'modes', fnNpzM))  # os.path.join(pathFldM, fnNpzM)
            Ts, ws, phasessM = [dataTMP[item] for item in ['Ts', 'ws', 'phasess']]
            #
            # initialize RKssNpz, kssNpz, meanGssNpz, stdGssNpz and gammasNpz; 2000-01-01; lm:2026-01-01; lr:2026-11-05
            RKssNpz, kssNpz, meanGssNpz, stdGssNpz, gammasNpz = [[] for _ in range(5)]
            #
            # run for modes to update RKssNpz, kssNpz, meanGssNpz, stdGssNpz and gammasNpz; 2000-01-01; lm:2026-01-01; lr:2026-11-05
            for posMode in range(len(Ts)):
                #
                # load T, w and phases; 2000-01-01; lm:2026-01-01; lr:2026-11-05
                T, w, phasesM = Ts[posMode], ws[posMode], phasessM[posMode]  # phasessM[posMode, :] = phasessM[posMode]
                #
                # filter phases; 2000-01-01; lm:2026-01-01; lr:2026-11-05
                if os.path.exists(pathMK) and dPar['phasor_filtering']:  # planviews
                    Lminpxl = 2 * np.pi * np.sqrt(grav * dPar['min_depth']) / w * ppmM  # WATCH OUT: shallow water dispersion
                    kcrtpxl = 2 * np.pi / Lminpxl  # WATCH OUT: cutoff wavenumber in pixels
                    phasesM = uli.SmoothPhasesRectangleFourier_2602(np.reshape(phasesM, (nrM, ncM)), kcrtpxl).ravel()
                    if dPar['generate_scratch_plots']:
                        pathScrJpg = os.path.join(pathFldMain, 'scratch', 'plots', video, 'modes', '{}_{}_filtered.jpg'.format(fnNpzMWE, str(posMode).zfill(6)))  # IMP*: nomenclature
                        uli.GHBathyPlotModes(pathScrJpg, xsM, ysM, phasesM, 0*phasesM, T, dGit['fs'], dGit['fs'], dGit['fontsize'], dpi=dGit['dpiLQ'])
                #
                # obtain RKs; 2000-01-01; lm:2026-01-01; lr:2026-11-05
                hsAux = [dPar['min_depth']+(item+1)/dPar['n_neighborhoods_K']*(dPar['max_depth']-dPar['min_depth']) for item in range(dPar['n_neighborhoods_K'])]
                RKs = np.asarray([dPar['coeff_radius_K'] * uli.THToLOneStep_2602(T, hAux, grav) for hAux in hsAux])[::-1]  # [::-1] is irrelevant now
                #
                # obtain wavenumbers ks; 2000-01-01; lm:2026-01-01; lr:2026-11-05
                ks = np.zeros((len(xsK), len(RKs)))  # IMP*
                for posRK, RK in enumerate(RKs):
                    if os.path.isfile(pathMK):  # planviews, mesh_M = mesh_K = mesh_MK
                        _, _, ks[:, posRK] = uli.ModesToWavenumbersStencil_2601(phasesM, ncM, nrM, 1./ppmM, RK, 15*np.pi/180, nOfIterMax=dPar['n_iter_K'])  # WATCH OUT: epsilon
                    else:
                        _, _, ks[:, posRK] = uli.ModesToWavenumbersGeneral_2604(phasesM, xsM, ysM, xsK, ysK, RK, 15*np.pi/180, nOfIterMax=dPar['n_iter_K'])  # WATCH OUT: epsilon
                #
                # update ks and obtain gammas; nans in both of them where gamma > 1.2; setting 1.0 or 2.0 instead of 1.2 is not so important; 2000-01-01; lm:2026-01-01; lr:2026-11-05
                for posRK in range(len(RKs)):
                    possB = np.where((ks[:, posRK] < 1.e-6) | (1.2 * ks[:, posRK] * grav < w ** 2))[0]  # WATCH OUT: epsilon 1.2
                    ks[possB, posRK] = np.nan  # IMP*
                gammas = w ** 2 / (grav * ks)  # ~ tanh(ks * h), but can go up to 1.2 and also be np.nan; gammas and ks have nans at the same positions
                #
                # obtain meanGs and stdGs; IMP*: nans where ks and gammas are nan and but also in more positions; 2000-01-01; lm:2026-01-01; lr:2026-11-05
                meanGs, stdGs = [np.full((len(xsK), len(RKs)), np.nan) for _ in range(2)]  # IMP*: initialized with np.nan
                for posK in range(len(xsK)):
                    dsToKTMP = np.hypot(xsK - xsK[posK], ysK - ysK[posK])
                    for posRK, RK in enumerate(RKs):
                        if np.isnan(ks[posK, posRK]):
                            continue  # meanGs and stdGs initialized with np.nan
                        RG = max(0.5 * 2 * np.pi / ks[posK, posRK], 2.1 * dPar['delta_MK'])  # WATCH OUT: epsilon ---same as Gloria---
                        possG = np.where((~np.isnan(ks[:, posRK])) & (dsToKTMP <= RG))[0]
                        if len(possG) < 3:  # WATCH OUT: epsilon ---same as Gloria---
                            continue  # meanGs and stdGs initialized with np.nan
                        meanGs[posK, posRK], stdGs[posK, posRK] = np.mean(gammas[possG, posRK]), np.std(gammas[possG, posRK])
                #
                # update RKssNpz, kssNpz, meanGssNpz, stdGssNpz and gammasNpz; 2000-01-01; lm:2026-01-01; lr:2026-11-05
                RKssNpz.append(RKs); kssNpz.append(ks); meanGssNpz.append(meanGs); stdGssNpz.append(stdGs); gammasNpz.append(gammas)
            #
            # inform; 2000-01-01; lm:2026-01-01; lr:2026-11-05
            print("\033[F\033[K{}{} Wavenumber field for modes at {} computed {}".format(' '*2*dGit['ind'], dGit['sB2'], fnNpzMWE, dGit['sOK']), flush=False)
            #
            # write pathOutNpz; 2000-01-01; lm:2026-01-01; lr:2026-11-05
            RKssNpz, kssNpz, meanGssNpz, stdGssNpz = [np.asarray(item) for item in [RKssNpz, kssNpz, meanGssNpz, stdGssNpz]]
            os.makedirs(os.path.dirname(pathOutNpz), exist_ok=True)
            np.savez(pathOutNpz, ws=ws, Ts=Ts, RKss=RKssNpz, kss=kssNpz, meanGss=meanGssNpz, stdGss=stdGssNpz)  # IMP*; gammas not saved
            #
            # write pathScrJpg; 2000-01-01; lm:2026-01-01; lr:2026-11-05
            if dPar['generate_scratch_plots']:
                for posMode in range(len(Ts)):
                    T, phasesM, RKs, ks, gammas, stdGs = Ts[posMode], phasessM[posMode], RKssNpz[posMode], kssNpz[posMode], gammasNpz[posMode], stdGssNpz[posMode]
                    pathScrJpg = os.path.join(pathFldMain, 'scratch', 'plots', video, 'wavenumbers', '{}_{}.jpg'.format(fnNpzMWE, str(posMode).zfill(6)))  # IMP*: nomenclature
                    uli.GHBathyPlotWavenumbers(pathScrJpg, xsM, ysM, T, phasesM, xsK, ysK, RKs, ztsK, ks, gammas, stdGs, dPar['max_depth'], dGit['fs'], dGit['fs'], dGit['fontsize'], dpi=dGit['dpiLQ'])
    #
    # clean; 2000-01-01; lm:2026-12-02; lr:2026-12-02
    try:
        uli.GHBathyClean_2603(pathFldMain, cleanScratch=False, cleanVideosInData=dPar['clean_videos_in_data'])
    except Exception:
        pass
    #
    return None
#
def ObtainB(pathFldMain, dVideosDNL=None):  # 2000-01-01; lm:2026-12-02; lr:2026-12-02
    #
    # '''
    # .- input pathFldMain is a string
    # .- input dVideosDNL is a dictionary or None
    # '''    
    #
    # check; 2000-01-01; lm:2026-10-01; lr:2026-11-05
    if not os.path.isdir(pathFldMain):
        raise RuntimeError("Unexpected condition: folder not found: '{}'".format(pathFldMain))
    #
    # obtain dPar and videos; 2000-01-01; lm:2026-10-01; lr:2026-11-05
    dPar, _ = uli.GHBathyLoadParAndVideos(pathFldMain, dVideosDNL=dVideosDNL)
    #
    # load xsB and ysB; 2000-01-01; lm:2026-10-01; lr:2026-11-05
    pathTMPTxt = os.path.join(pathFldMain, 'output', 'numerics', 'mesh_B.txt')  # IMP*: nomenclature
    if not os.path.isfile(pathTMPTxt):
        raise RuntimeError("Unexpected condition: file not found: '{}'".format(pathTMPTxt))
    dataTMP = np.loadtxt(pathTMPTxt, usecols=range(2), dtype=float, ndmin=2)
    xsB, ysB = [dataTMP[:, item] for item in range(2)]
    #
    # run for dates; 2000-01-01; lm:2026-10-01; lr:2026-11-05
    for date12 in sorted(dPar['videos4dates'].keys()):  # date12 is date up to minutes; the keys of dPar['videos4dates']
        #
        # inform; 2000-01-01; lm:2026-10-01; lr:2026-11-05
        print("{}{} Computing bathymetry for date {}".format(' ' * dGit['ind'], dGit['sB1'], date12), flush=True)
        #
        # obtain pathOutZETxt and pathOutXYZETxt and skip; 2000-01-01; lm:2026-10-01; lr:2026-11-05
        pathOutZETxt = os.path.join(pathFldMain, 'output', 'numerics', 'bathymetries', '{}.txt'.format(date12))  # IMP*: nomenclature
        pathOutXYZETxt = os.path.join(pathFldMain, 'output', 'numerics', 'bathymetries', '{}_xyze.txt'.format(date12))  # IMP*: nomenclature
        if os.path.isfile(pathOutZETxt) and os.path.isfile(pathOutXYZETxt) and not dPar['overwrite']:
            zbsB = np.loadtxt(pathOutZETxt, usecols=range(2), dtype=float, ndmin=2)[:, 0]  # only to inform
            print("\033[F\033[K{}{} Bathymetry for date {} was already available: {} points {}".format(' ' * dGit['ind'], dGit['sB1'], date12, np.sum(~np.isnan(zbsB)), dGit['sOK']), flush=True)
            continue
        #
        # load dXsK, dYsK, dZtsK, dModesK, dTmaxs (for each video) and deltaK (unique); 2000-01-01; lm:2026-10-01; lr:2026-11-05
        dXsK, dYsK, dZtsK, dModesK, dTmaxs = {}, {}, {}, {}, {}
        for posVideo, video in enumerate(dPar['videos4dates'][date12]):
            #
            # load dXsK, dYsK, dZtsK and deltaK; 2000-01-01; lm:2026-10-01; lr:2026-11-05
            pathK, pathMK = [os.path.join(pathFldMain, 'scratch', 'numerics', video, 'mesh_{}.npz'.format(item)) for item in ['K', 'MK']]
            if os.path.isfile(pathMK):  # IMP*: prioritizes pathMK
               pathMeshNpz, deltaK = pathMK, dPar['delta_MK']
            else:  # pathK exists
               pathMeshNpz, deltaK = pathK, dPar['delta_K']
            if posVideo == 0:
                deltaK0 = deltaK  # unique for all videos
            else:
                if not np.isclose(deltaK, deltaK0, atol=1e-6):  # unique for all videos
                    raise RuntimeError("Unexpected condition: delta_MK or delta_K is not constant: '{}' vs '{}'".format(deltaK, deltaK0))
            dataTMP = np.load(pathMeshNpz)
            dXsK[video], dYsK[video], dZtsK[video] = dataTMP['xs'], dataTMP['ys'], dataTMP['zts']
            #
            # load dModesK and dTmaxs; dModesK[video] is a list of tuples (w, RKs, ks, meanGs, stdGs); 2000-01-01; lm:2026-10-01; lr:2026-11-05
            dModesK[video] = []
            pathFldK = os.path.join(pathFldMain, 'scratch', 'numerics', video, 'wavenumbers')
            if not os.path.isdir(pathFldK) or len(os.listdir(pathFldK)) == 0:
                continue  # dModesK[video] = []; next video
            Tmax = 0
            for fnNpz in sorted(os.listdir(pathFldK)):
                dataTMP = np.load(os.path.join(pathFldK, fnNpz))
                ws, RKss, kss, meanGss, stdGss = [dataTMP[item] for item in ['ws', 'RKss', 'kss', 'meanGss', 'stdGss']]  # IMP*: sorted as xsK
                for posMode in range(len(ws)):
                    w, RKs, ksK, meanGsK, stdGsK = [item[posMode] for item in [ws, RKss, kss, meanGss, stdGss]]  # IMP*: according to ObtainK
                    if not (ksK.shape == meanGsK.shape == stdGsK.shape == (len(dXsK[video]), len(RKs))):  # IMP*: avoidable check for readability
                        raise RuntimeError("Unexpected condition: invalid shapes in '{}'".format(os.path.join(pathFldK, fnNpz)))
                    dModesK[video].append((w, RKs, ksK, meanGsK, stdGsK))
                Tmax = max(Tmax, np.max(2 * np.pi / ws))
            dTmaxs[video] = Tmax
        #
        # obtain zbsB and RsB; 2000-01-01; lm:2026-10-01; lr:2026-11-05
        zbsB, RsB = [np.full(len(xsB), np.nan) for _ in range(2)]  # IMP*: initialized as np.nan
        for posB in range(len(xsB)):  # IMP*: run for each point of the mesh_B
            #
            # obtain gammasA, wsA, ztsA, meanGsA and dsToKA; information (A)round posB; no nan values allowed; 2000-01-01; lm:2026-10-01; lr:2026-11-05
            gammasA, wsA, ztsA, meanGsA, dsToKA = [[] for _ in range(5)]
            for video in dPar['videos4dates'][date12]:
                #
                # skip; 2000-01-01; lm:2026-10-01; lr:2026-11-05
                if len(dModesK[video]) == 0:
                    continue
                #
                # obtain ztsK and dsToK; 2000-01-01; lm:2026-10-01; lr:2026-11-05
                ztsK, dsToK = dZtsK[video], np.hypot(dXsK[video] - xsB[posB], dYsK[video] - ysB[posB])
                #
                # obtain possC and (C)rop ztsK and dsToK; 2000-01-01; lm:2026-10-01; lr:2026-11-05
                Lmax = 1. * grav * dTmaxs[video] ** 2 / (2 * np.pi)
                Rmax = max(dPar['coeff_radius_B'] * Lmax, 2.1 * deltaK)
                possC = np.where(dsToK <= Rmax)[0]
                ztsK, dsToK = [item[possC] for item in [ztsK, dsToK]]
                #
                # update gammasA, wsA, ztsA, meanGsA and dsToKA running through modes; 2000-01-01; lm:2026-10-01; lr:2026-11-05
                for (w, RKs, ksK, meanGsK, stdGsK) in dModesK[video]:
                    # crop ksK, meanGsK and stdGsK; 2000-01-01; lm:2026-10-01; lr:2026-11-05
                    ksK, meanGsK, stdGsK = [item[possC, :] for item in [ksK, meanGsK, stdGsK]]  # can contain nans; meanGsK and stdGsK at the same positions, including all nans of ksK
                    # run through RKs
                    for posRK in range(len(RKs)):
                        # skip; 2000-01-01; lm:2026-10-01; lr:2026-11-05
                        if np.all(np.isnan(meanGsK[:, posRK])):
                            continue
                        # obtain possG; 2000-01-01; lm:2026-10-01; lr:2026-11-05
                        gs0K = stdGsK[:, posRK]  # can contain nans
                        gs1K = np.abs(w ** 2 / (grav * ksK[:, posRK]) - meanGsK[:, posRK])  # can contain nans
                        possG = np.where(~np.isnan(gs0K) & ~np.isnan(gs1K) & (gs0K <= dPar['gamma_std_cutoff']) & (gs1K <= dPar['gamma_std_cutoff']))[0]
                        if len(possG) == 0:
                            continue
                        # update gammasA, wsA, ztsA, meanGsA and dsToKA; VERY IMP*: no nan values; 2000-01-01; lm:2026-10-01; lr:2026-11-05
                        gammasH, wsH, ztsH, meanGsH, dsToKH = w ** 2 / (grav * ksK[possG, posRK]), [w] * len(possG), ztsK[possG], meanGsK[possG, posRK], dsToK[possG]
                        gammasA.extend(gammasH), wsA.extend(wsH), ztsA.extend(ztsH), meanGsA.extend(meanGsH), dsToKA.extend(dsToKH)
            #
            # check gammasA, wsA, ztsA, meanGsA and dsToKA and skip; 2000-01-01; lm:2026-10-01; lr:2026-11-05
            gammasA, wsA, ztsA, meanGsA, dsToKA = [np.asarray(item) for item in [gammasA, wsA, ztsA, meanGsA, dsToKA]]
            if len(gammasA) == 0:
                continue  # zbsB and RsB initialized as np.nan
            if False:  # avoidable check for readability
                if np.any(np.isnan(gammasA)) or np.any(np.isnan(wsA)) or np.any(np.isnan(ztsA)) or np.any(np.isnan(meanGsA)) or np.any(np.isnan(dsToKA)):
                    raise RuntimeError("Unexpected condition: nan values in gammasA, wsA, ztsA, meanGsA or dsToKA")
            #
            # obtain poss0 and R; 2000-01-01; lm:2026-10-01; lr:2026-11-05
            poss0 = np.where(dsToKA <= 1.1 * np.min(dsToKA) + 1.e-3)[0]
            L = np.mean(2. * np.pi * grav * meanGsA[poss0] / wsA[poss0] ** 2)
            R = max([dPar['coeff_radius_B'] * L, 2.1 * deltaK])
            poss0 = np.where(dsToKA <= R)[0]  # IMP*; rewrite
            if len(poss0) < 10:
                continue
            #
            # obtain zb and auxiliar R; 2000-01-01; lm:2026-10-01; lr:2026-11-05
            zb = uli.ObtainZb_2604(gammasA[poss0], wsA[poss0], ztsA[poss0], dPar['min_depth'], dPar['max_depth'], dPar['gamma_std_cutoff'], grav=grav, margin=dPar['zb_search_range'])  # WATCH OUT: epsilon
            if not np.isfinite(zb):
                continue  # IMP*: initialized as np.nan
            #
            # update zbsB and RsB; 2000-01-01; lm:2026-10-01; lr:2026-11-05
            zbsB[posB], RsB[posB] = zb, R
        #
        # obtain ezbsB; 2000-01-01; lm:2026-10-01; lr:2026-11-05
        ezbsB = np.full(len(xsB), np.nan)
        for posB in range(len(xsB)):
            if np.isnan(zbsB[posB]) or np.isnan(RsB[posB]):
                continue  # ezbsB initialized as np.nan
            possTMP = np.where(np.hypot(xsB - xsB[posB], ysB - ysB[posB]) <= RsB[posB])[0]
            if len(possTMP) < 3:  # WATCH OUT: epsilon; 2000-01-01; lm:2026-03-02; lr:2026-04-14
                continue  # ezbsB initialized as np.nan
            ezbsB[posB] = np.std(zbsB[possTMP])  # VERY IMP*: WATCH OUT: not np.nanstd, so that if any zbsB is nan, ezbsB is nan
        #
        # update zbsB and inform; 2000-01-01; lm:2026-10-01; lr:2026-11-05
        zbsB[np.isnan(ezbsB)] = np.nan
        print("\033[F\033[K{}{} Bathymetry for date {} computed: {} points {}".format(' ' * dGit['ind'], dGit['sB1'], date12, np.sum(~np.isnan(zbsB)), dGit['sOK']), flush=True)
        #
        # skip; 2000-01-01; lm:2026-12-23; lr:2026-12-23
        if np.sum(~np.isnan(zbsB)) == 0:  # does not write results for date12 if no points are available
            for pathTMP in [pathOutZETxt, pathOutXYZETxt]:  # IMP*: old results would be used by PerformKalman
                if os.path.isfile(pathTMP):
                    os.remove(pathTMP)
            continue
        #
        # write pathOutZETxt and pathOutXYZETxt; 2000-01-01; lm:2026-10-01; lr:2026-11-05
        os.makedirs(os.path.dirname(pathOutZETxt), exist_ok=True)
        with open(pathOutZETxt, 'w') as fileout:
            for posB in range(len(xsB)):
                fileout.write('{:9.3f} {:9.3f}\n'.format(zbsB[posB], ezbsB[posB]))  # IMP*: format
        os.makedirs(os.path.dirname(pathOutXYZETxt), exist_ok=True)
        with open(pathOutXYZETxt, 'w') as fileout:
            for posB in range(len(xsB)):
                fileout.write('{:12.3f} {:12.3f} {:9.3f} {:9.3f}\n'.format(xsB[posB], ysB[posB], zbsB[posB], ezbsB[posB]))  # IMP*: format
        #
        # obtain thereIsGTB and zbsGTB; 2000-01-01; lm:2026-10-01; lr:2026-11-05
        pathGTBTxt = os.path.join(pathFldMain, 'data', 'ground_truth', '{}_GT_xyz.txt'.format(date12))  # IMP*: nomenclature
        thereIsGTB = os.path.isfile(pathGTBTxt)
        if thereIsGTB:
            # obtain zbsGTB
            dataTMP = np.loadtxt(pathGTBTxt, usecols=range(3), dtype=float, ndmin=2)
            xsGT, ysGT, zbsGT = [dataTMP[:, item] for item in range(3)]
            zbsGTB = griddata((xsGT, ysGT), zbsGT, (xsB, ysB), method='linear', fill_value=np.nan)  # IMP*: np.nan outside the convex hull
            # write zbsGTB
            pathOutZETxt = os.path.join(pathFldMain, 'output', 'numerics', 'bathymetries', '{}_GT.txt'.format(date12))  # IMP*: nomenclature
            os.makedirs(os.path.dirname(pathOutZETxt), exist_ok=True)
            with open(pathOutZETxt, 'w') as fileout:
                for posB in range(len(xsB)):
                    fileout.write('{:9.3f}\n'.format(zbsGTB[posB]))  # IMP*: format
        else:
            zbsGTB = None
        #
        # write pathOutPng; 2000-01-01; lm:2026-10-01; lr:2026-11-05
        pathOutPng = os.path.join(pathFldMain, 'output', 'plots', 'bathymetries', '{}.png'.format(date12))  # IMP*: nomenclature
        uli.GHBathyPlotBath(pathOutPng, date12, xsB, ysB, zbsB, ezbsB, dPar['min_depth'], dPar['max_depth'], dGit['fw'], dGit['fh'], dGit['fontsize'], dpi=dGit['dpiHQ'], thereIsGT=thereIsGTB, zbsGT=zbsGTB)
    #
    # clean; 2000-01-01; lm:2026-12-02; lr:2026-12-02
    try:
        uli.GHBathyClean_2603(pathFldMain, cleanScratch=dPar['clean_scratch'], cleanVideosInData=dPar['clean_videos_in_data'])
    except Exception:
        pass
    #
    return None
#
def PerformKalman(pathFldMain):  # 2000-01-01; lm:2026-10-18; lr:2026-11-30
    #
    # '''
    # .- input pathFldMain is a string
    # '''    
    #
    # checks; 2000-01-01; lm:2026-10-01; lr:2026-11-30
    if not os.path.isdir(pathFldMain):
        raise RuntimeError("Unexpected condition: folder not found: '{}'".format(pathFldMain))
    #
    # obtain dPar; 2000-01-01; lm:2026-10-01; lr:2026-11-30
    dPar = uli.GHLoadPar(pathFldMain)
    #
    # load xsB and ysB; 2000-01-01; lm:2026-10-01; lr:2026-11-30
    pathTMPTxt = os.path.join(pathFldMain, 'output', 'numerics', 'mesh_B.txt')  # IMP*: nomenclature
    dataTMP = np.loadtxt(pathTMPTxt, usecols=range(2), dtype=float, ndmin=2)
    xsB, ysB = [dataTMP[:, item] for item in range(2)]
    #
    # obtain pathFldOutBat and fnsTxts; 2000-01-01; lm:2026-10-01; lr:2026-11-30
    pathFldOutBat = os.path.join(pathFldMain, 'output', 'numerics', 'bathymetries')
    if not os.path.isdir(pathFldOutBat) or len(os.listdir(pathFldOutBat)) == 0:
        print("{}{} No bathymetries available to filter {}".format(' '*dGit['ind'], dGit['sB1'], dGit['sWO']), flush=True)
        return None
    fnsTxts = sorted([item for item in os.listdir(pathFldOutBat) if len(item) == 16 and item[:12].isdigit() and item.endswith('.txt')])  # IMP*: len() == 16 and sorted
    if len(fnsTxts) == 0:
        print("{}{} No bathymetries available to filter {}".format(' '*dGit['ind'], dGit['sB1'], dGit['sWO']), flush=True)
        return None
    #
    # obtain pathFldOutKal and skip; 2000-01-01; lm:2026-10-01; lr:2026-11-30
    pathFldOutKal = os.path.join(pathFldMain, 'output', 'numerics', 'bathymetries_Kalman')
    fnsTMP = [item for item in fnsTxts if dPar['Kalman_start'] <= item[:12] <= dPar['Kalman_end']]
    if len(fnsTMP) == 0:
        print("{}{} No bathymetries within the Kalman period {}".format(' '*dGit['ind'], dGit['sB1'], dGit['sWO']), flush=True)
        return None
    if not dPar['overwrite'] and all(os.path.isfile(os.path.join(pathFldOutKal, item)) for item in fnsTMP):  # IMP*
        print("{}{} All bathymetries were already Kalman-filtered: {} files found {}".format(' '*dGit['ind'], dGit['sB1'], len(fnsTMP), dGit['sOK']), flush=True)
        return None
    #
    # load zbsB, ezbsB, datenumsB, datenum0 and datenum1; 2000-01-01; lm:2026-10-01; lr:2026-11-30
    zbsB, ezbsB = [np.zeros((len(xsB), len(fnsTxts))) for _ in range(2)]
    for posFn, fnTxt in enumerate(fnsTxts):  # IMP*: fnsTxts are sorted
        pathTMP = os.path.join(pathFldOutBat, fnTxt)
        dataTMP = np.loadtxt(pathTMP, dtype=float, ndmin=2)
        if dataTMP.shape != (len(xsB), 2):
            raise RuntimeError("Unexpected condition: invalid bathymetry shape in '{}'".format(pathTMP))
        zbsB[:, posFn], ezbsB[:, posFn] = [dataTMP[:, item] for item in range(2)]
    datenumsB = [uli.DateToDatenum_2504('{}00000'.format(item[:12])) for item in fnsTxts]  # IMP*: nomenclature
    datenum0, datenum1 = [uli.DateToDatenum_2504('{}00000'.format(dPar[item])) for item in ['Kalman_start', 'Kalman_end']]
    #
    # obtain zbsKal and ezbsKal; 2000-01-01; lm:2026-10-01; lr:2026-11-30
    print("{}{} Computing Kalman filtered bathymetries".format(' '*dGit['ind'], dGit['sB1']), flush=True)
    zbsBKal, ezbsBKal = uli.BasicWalmanFilter_2610(zbsB, ezbsB, datenumsB, dPar['variance_per_day'], dPar['Kalman_memory_days'], eMax=dPar['Kalman_ezbMax'])
    print("\033[F\033[K{}{} Kalman filtered bathymetries computed {}".format(' '*dGit['ind'], dGit['sB1'], dGit['sOK']), flush=True)
    #
    # run through fnsTxts; 2000-01-01; lm:2026-10-01; lr:2026-11-30
    for posFn, fnTxt in enumerate(fnsTxts):
        #
        # skip; 2000-01-01; lm:2026-10-01; lr:2026-11-30
        if not (datenum0 <= datenumsB[posFn] <= datenum1):
            continue
        #
        # write pathOutTxt; 2000-01-01; lm:2026-10-01; lr:2026-11-30
        pathOutTxt = os.path.join(pathFldOutKal, fnTxt)
        os.makedirs(os.path.dirname(pathOutTxt), exist_ok=True)
        with open(pathOutTxt, 'w') as fileout:
            for posB in range(len(xsB)):
                fileout.write('{:9.3f} {:9.3f}\n'.format(zbsBKal[posB, posFn], ezbsBKal[posB, posFn]))  # IMP*: format
        #
        # write ground truth in mesh_B; 2000-01-01; lm:2026-10-01; lr:2026-11-30
        pathGTBTxt = os.path.join(pathFldMain, 'data', 'ground_truth', '{}_GT_xyz.txt'.format(fnTxt[:12]))
        thereIsGTB = os.path.isfile(pathGTBTxt)
        if thereIsGTB:
            dataTMP = np.loadtxt(pathGTBTxt, usecols=range(3), dtype=float, ndmin=2)
            xsGT, ysGT, zbsGT = [dataTMP[:, item] for item in range(3)]
            zbsGTB = griddata((xsGT, ysGT), zbsGT, (xsB, ysB), method='linear', fill_value=np.nan)
            pathOutGTTxt = os.path.join(pathFldOutKal, '{}_GT.txt'.format(fnTxt[:12]))  # IMP*: nomenclature
            with open(pathOutGTTxt, 'w') as fileout:
                for posB in range(len(xsB)):
                    fileout.write('{:9.3f}\n'.format(zbsGTB[posB]))  # IMP*: format
        else:
            zbsGTB = None
        #
        # write plot; 2000-01-01; lm:2026-10-01; lr:2026-11-30
        pathOutPng = os.path.join(pathFldMain, 'output', 'plots', 'bathymetries_Kalman', '{}.png'.format(fnTxt[:12]))
        uli.GHBathyPlotBath(pathOutPng, fnTxt[:12], xsB, ysB, zbsBKal[:, posFn], ezbsBKal[:, posFn], dPar['min_depth'], dPar['max_depth'], dGit['fw'], dGit['fh'], dGit['fontsize'], dpi=dGit['dpiLQ'], thereIsGT=thereIsGTB, zbsGT=zbsGTB, title2=r'$\sigma$-estimated [m]')
        #
        # inform; 2000-01-01; lm:2026-10-01; lr:2026-11-30
        nOfPoints = int(np.count_nonzero(np.isfinite(zbsBKal[:, posFn])))
        print("\033[F\033[K{}{} Kalman filtered bathymetry for date {} computed: {} points {}".format(' '*dGit['ind'], dGit['sB1'], fnTxt[:12], nOfPoints, dGit['sOK']), flush=True)
        #
    #
    return None
#
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~~~~ by Gonzalo Simarro, Daniel Calvete and Erwin Bergsma ~~~~~~~~~~~~~~~~~
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
