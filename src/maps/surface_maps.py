import numpy as np
import pandas as pd
import nibabel as nib
import os
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

### Category ROIs drawn as outlines on every map, same set and colors as brain_maps.py
ROIS = {'FFA1': 'face', 'FFA2': 'face', 'PPA': 'place', 'FBA': 'body', 'VWFA1': 'character', 'VWFA2': 'character', 'vobjects': 'object'}
ROI_COLORS = {'FFA1': '#e8443a', 'FFA2': '#e8443a', 'PPA': '#2f9e44', 'FBA': '#f08c00', 'VWFA1': '#1c7ed6', 'VWFA2': '#1c7ed6', 'vobjects': '#ae3ec9'}
HEMIS = {'lh': 'L', 'rh': 'R'}


def import_subject(sub, fs_dir):
    ### Same files as cortex.freesurfer.import_subj, which needs the FreeSurfer binaries; nibabel does the conversion here
    if sub in cortex.db.subjects:
        return
    cortex.db.make_subj(sub)
    store = os.path.join(cortex.database.default_filestore, sub)
    t1 = nib.load('%s/%s/mri/T1.mgz' % (fs_dir, sub))
    for fs_name, name in (('T1', 'raw'), ('aseg', 'aseg'), ('brainmask', 'raw_wm')):
        nib.save(nib.Nifti1Image(np.asanyarray(nib.load('%s/%s/mri/%s.mgz' % (fs_dir, sub, fs_name)).dataobj), t1.affine), '%s/anatomicals/%s.nii.gz' % (store, name))

    ### Surfaces go in scanner coordinates, as mris_convert --to-scanner would write them
    tkr_to_scanner = t1.affine @ np.linalg.inv(t1.header.get_vox2ras_tkr())
    for hemi in HEMIS:
        for fs_name, name in (('white', 'wm'), ('pial', 'pia'), ('inflated', 'inflated')):
            pts, polys = nib.freesurfer.read_geometry('%s/%s/surf/%s.%s' % (fs_dir, sub, hemi, fs_name))
            formats.write_gii('%s/surfaces/%s_%s.gii' % (store, name, hemi), pts=pts @ tkr_to_scanner[:3, :3].T + tkr_to_scanner[:3, 3], polys=polys)

        ### Flat patch: axis order and flip follow cortex.freesurfer.import_flat
        patch = freesurfer.parse_patch('%s/%s/surf/%s.cortex.patch.flat' % (fs_dir, sub, hemi))
        idx = np.abs(patch['vert']) - 1
        flat = np.zeros((len(pts), 3))
        flat[idx] = np.c_[patch['y'], -patch['x'], patch['z']]
        in_patch = np.zeros(len(pts), bool)
        in_patch[idx] = True
        formats.write_gii('%s/surfaces/flat_%s.gii' % (store, hemi), pts=flat, polys=polys[in_patch[polys].all(1)])

    ### pycortex stores these negated relative to FreeSurfer
    for fs_name, name in (('sulc', 'sulcaldepth'), ('thickness', 'thickness'), ('curv', 'curvature')):
        lh, rh = [nib.freesurfer.read_morph_data('%s/%s/surf/%s.%s' % (fs_dir, sub, h, fs_name)) for h in HEMIS]
        np.savez('%s/surface-info/%s.npz' % (store, name), left=-lh, right=-rh)
    ### Refresh in place: pycortex modules hold their own reference to this object
    cortex.db.__init__()


def project_to_surface(weights, vox, ref, fs_dir, sub, n_depths=6):
    ### Mean weight of the kept voxels met along the white-to-pial line of each vertex; NaN if none
    t1 = nib.load('%s/%s/mri/T1.mgz' % (fs_dir, sub))
    tkr_to_voxel = np.linalg.inv(ref.affine) @ t1.affine @ np.linalg.inv(t1.header.get_vox2ras_tkr())
    lookup = -np.ones(ref.shape, dtype=int)
    lookup[vox[:, 0], vox[:, 1], vox[:, 2]] = np.arange(len(vox))

    out = {}
    for hemi in HEMIS:
        white = nib.freesurfer.read_geometry('%s/%s/surf/%s.white' % (fs_dir, sub, hemi))[0]
        pial = nib.freesurfer.read_geometry('%s/%s/surf/%s.pial' % (fs_dir, sub, hemi))[0]
        total, count = np.zeros((len(white), weights.shape[1])), np.zeros(len(white))
        for t in np.linspace(0, 1, n_depths):
            p = white + (pial - white) * t
            ijk = np.rint(p @ tkr_to_voxel[:3, :3].T + tkr_to_voxel[:3, 3]).astype(int)
            ok = ((ijk >= 0) & (ijk < ref.shape)).all(1)
            hit = np.full(len(p), -1)
            hit[ok] = lookup[tuple(ijk[ok].T)]
            total[hit >= 0] += weights[hit[hit >= 0]]
            count[hit >= 0] += 1
        with np.errstate(invalid='ignore'):
            out[hemi] = total / count[:, None]
    return out


def load_outlines(bids_dir, sub, hemi, polys):
    ### Vertices on the edge of each ROI: faces with some but not all vertices inside
    out = {}
    for r, d in ROIS.items():
        f = '%s/derivatives/rois/%s/%s/%s_hemi-%s_space-fsnative_label-%s_mask.func.gii' % (bids_dir, sub, d, sub, HEMIS[hemi], r)
        if os.path.exists(f):
            m = nib.load(f).darrays[0].data > 0
            n = m[polys].sum(1)
            out[r] = np.unique(polys[(n > 0) & (n < 3)])
    return out


def ventral_scene(fs_dir, bids_dir, sub, gap=12.):
    ### Geometry for the view from below: anterior is up and the subject's left is on the right, as in brain_maps.py
    scene, offset = [], 0.
    for hemi in ('rh', 'lh'):
        pts, polys = nib.freesurfer.read_geometry('%s/%s/surf/%s.inflated' % (fs_dir, sub, hemi))
        curv = nib.freesurfer.read_morph_data('%s/%s/surf/%s.curv' % (fs_dir, sub, hemi))
        a, b, c = pts[polys[:, 0]], pts[polys[:, 1]], pts[polys[:, 2]]
        ### Keep faces pointing down at the camera, drawn farthest first
        faces_camera = np.cross(b - a, c - a)[:, 2] < 0
        polys = polys[faces_camera]
        polys = polys[np.argsort(-pts[polys].mean(1)[:, 2])]
        ### From below, the subject's +x (right) points to the left of the image
        xy = np.c_[pts[:, 0].max() - pts[:, 0] + offset, pts[:, 1]]
        offset = xy[:, 0].max() + gap
        visible = np.zeros(len(pts), bool)
        visible[polys] = True
        scene.append({'hemi': hemi, 'xy': xy, 'polys': polys, 'verts': xy[polys], 'curv': curv, 'visible': visible, 'outlines': load_outlines(bids_dir, sub, hemi, polys)})
    return scene


def draw_ventral(ax, scene, surf_data, vmax, cmap=plt.cm.inferno):
    for s in scene:
        ### Binary curvature background, then the component over it wherever it has data
        vals = surf_data[s['hemi']][s['polys']]
        n = np.isfinite(vals).sum(1)
        with np.errstate(invalid='ignore'):
            face_val = np.nansum(vals, axis=1) / n
        colors = np.where((s['curv'][s['polys']].mean(1) > 0)[:, None], [[.33, .33, .33, 1]], [[.62, .62, .62, 1]])
        has = n > 0
        colors[has] = cmap(np.clip(face_val[has] / vmax, 0, 1))
        ax.add_collection(PolyCollection(s['verts'], facecolors=colors, edgecolors='none', antialiaseds=False, rasterized=True))
        for r, verts in s['outlines'].items():
            verts = verts[s['visible'][verts]]
            ax.scatter(*s['xy'][verts].T, s=1.2, c=ROI_COLORS[r], linewidths=0)
    ### Zoom to where there is data, across both hemispheres
    all_xy = np.vstack([s['xy'] for s in scene])
    data_y = np.concatenate([s['xy'][np.isfinite(surf_data[s['hemi']]), 1] for s in scene])
    ax.set_xlim(all_xy[:, 0].min() - 3, all_xy[:, 0].max() + 3)
    ax.set_ylim(all_xy[:, 1].min() - 3, data_y.max() + 15)
    ax.set_aspect('equal')
    ax.figure.set_size_inches(7, 7 * np.ptp(ax.get_ylim()) / np.ptp(ax.get_xlim()))
    ax.text(.01, .01, 'R', color='white', fontsize=10, transform=ax.transAxes)
    ax.text(.99, .01, 'L', color='white', fontsize=10, ha='right', transform=ax.transAxes)
    handles = [plt.Line2D([], [], marker='o', ms=3, ls='', color=c, label=r) for r, c in ROI_COLORS.items() if r[-1] != '2']
    ax.legend(handles=handles, labels=[h.get_label().rstrip('1') for h in handles], loc='upper center', bbox_to_anchor=(.5, .96), ncol=len(handles), fontsize=6, frameon=False, labelcolor='white', handletextpad=0, columnspacing=.8)
    ax.set_axis_off()


if __name__=='__main__':
    ### Imported here so composite_maps.py can reuse the drawing code without pycortex
    import cortex
    from cortex import formats, freesurfer
    parser = argparse.ArgumentParser(description='Inflated surface maps of consensus NMF components with pycortex')
    parser.add_argument('--subj', default=1, type=int, help='Subject number')
    parser.add_argument('--weights', default=None, type=str, help='Voxel weights from brain_maps.py (voxels x components)')
    parser.add_argument('--voxels', default=None, type=str, help='Voxel coordinates from prepare_data.py')
    parser.add_argument('--scores', default=None, type=str, help='Optional output of label_components.py, used to title the panels')
    parser.add_argument('--fs_dir', default='./freesurfer/', type=str, help='Directory of FreeSurfer subjects')
    parser.add_argument('--bids_dir', default='/home/jovyan/shared/laion-fmri', type=str, help='LAION-fMRI dataset root')
    parser.add_argument('--save_dir', default='./results_shared/surface_maps/', type=str, help='Directory for figures and the viewer')
    parser.add_argument('--no_viewer', action='store_true', help='Skip the interactive pycortex viewer')
    args = parser.parse_args()
    sub = 'sub-%02d' % args.subj
    weights_file = args.weights or './results_shared/brain_maps/subj%02d_voxel_weights.npy' % args.subj
    voxels_file = args.voxels or './ventral_visual_data_shared/subj%d_voxels.npy' % args.subj
    fig_dir = os.path.join(args.save_dir, 'subj%02d' % args.subj)
    os.makedirs(fig_dir, exist_ok=True)

    W = np.load(weights_file)
    vox = np.load(voxels_file)
    assert len(W) == len(vox), 'voxel weights do not match the voxel list'
    ref = nib.load('%s/derivatives/rois/%s/laion/%s_space-T1w_res-1pt8_label-laionventral_mask.nii.gz' % (args.bids_dir, sub, sub))

    import_subject(sub, args.fs_dir)
    surf = project_to_surface(W, vox, ref, args.fs_dir, sub)
    print('Vertices with data: %s' % {h: int(np.isfinite(v[:, 0]).sum()) for h, v in surf.items()})

    ### Each component on its own scale, so maps show where it loads rather than how large it is
    vmax = np.nanpercentile(np.vstack(list(surf.values())), 99, axis=0)
    titles = ['c%02d' % (k + 1) for k in range(W.shape[1])]
    if args.scores:
        scores = pd.read_csv(args.scores)
        best = scores.loc[scores.groupby('component').r.idxmax()].set_index('component')
        titles = ['c%02d %s r=%.2f' % (k + 1, best.label[k + 1], best.r[k + 1]) for k in range(W.shape[1])]

    scene = ventral_scene(args.fs_dir, args.bids_dir, sub)
    for k in range(W.shape[1]):
        fig, ax = plt.subplots(dpi=200)
        draw_ventral(ax, scene, {h: v[:, k] for h, v in surf.items()}, vmax[k])
        ax.text(.5, .985, '%s  %s' % (sub, titles[k]), color='white', fontsize=9, ha='center', va='top', transform=ax.transAxes)
        fig.subplots_adjust(0, 0, 1, 1)
        fig.savefig(os.path.join(fig_dir, 'subj%02d_comp%02d_inflated_ventral.png' % (args.subj, k + 1)), facecolor='black')
        plt.close(fig)
    print('Saved %d inflated maps to %s' % (W.shape[1], fig_dir))

    if not args.no_viewer:
        data = {titles[k]: cortex.Vertex(np.r_[surf['lh'][:, k], surf['rh'][:, k]], sub, vmin=0, vmax=vmax[k], cmap='inferno') for k in range(W.shape[1])}
        cortex.webgl.make_static(os.path.join(fig_dir, 'viewer'), cortex.Dataset(**data), types=('inflated',), recache=True)
        print('Saved viewer to %s' % os.path.join(fig_dir, 'viewer'))
