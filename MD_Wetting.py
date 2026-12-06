#!/usr/bin/env python3
"""Post-processing and wettability prediction for Jarray et al., Soft Matter (2020).
DOI: 10.1039/D0SM00197J. This module does not run or validate LAMMPS force fields.
All HSPs are MPa**0.5 = (J/cm**3)**0.5, lengths are angstrom, tensions mN/m.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
DEFAULT_DATA = DATA / 'screening_materials.csv'
ALPHA = 0.504
BETA = 0.6225
K = 0.0171
# LAMMPS real energy (kcal/mol of simulation boxes), box volume in A^3.
KCAL_MOL_A3_TO_MPA = 4184.0 / 6.02214076e23 / 1e-30 / 1e6


def positive(x, name):
    x = float(x)
    if not math.isfinite(x) or x <= 0:
        raise ValueError(f'{name} must be finite and positive')
    return x


def hsp_array(delta):
    d = np.asarray(delta, dtype=float)
    if d.shape != (3,) or not np.all(np.isfinite(d)) or np.any(d < 0):
        raise ValueError('HSP must contain three finite nonnegative numbers: d, p, h')
    return d


def weights(beta):
    return np.array([1., positive(beta, 'beta'), float(beta)])


@dataclass(frozen=True)
class Material:
    name: str
    delta_d: float
    delta_p: float
    delta_h: float
    volume_A3: float
    area_A2: float
    molar_volume_cm3_mol: float | None = None

    def __post_init__(self):
        hsp_array(self.hsp)
        positive(self.volume_A3, 'accessible volume'); positive(self.area_A2, 'accessible area')
        if self.molar_volume_cm3_mol is not None:
            positive(self.molar_volume_cm3_mol, 'molar volume')

    @property
    def hsp(self):
        return np.array([self.delta_d, self.delta_p, self.delta_h], dtype=float)

    @property
    def total(self):
        return float(np.linalg.norm(self.hsp))  # Eq. 3

    @property
    def geometry(self):
        return self.volume_A3 / self.area_A2


def surface_tension(m: Material, method=7, alpha=ALPHA, beta=BETA, k=K):
    """Eq. 5, 6 or 7. Eq. 7: 1 MPa*A = 0.1 mN/m."""
    d = m.hsp
    if method == 7:
        return float(0.1 * positive(alpha, 'alpha') * m.geometry * np.dot(weights(beta), d*d))
    if method not in (5, 6): raise ValueError('method must be 5, 6 or 7')
    vm = positive(m.molar_volume_cm3_mol, 'molar volume') if m.molar_volume_cm3_mol is not None else None
    if vm is None: raise ValueError('Equations 5 and 6 require molar volume in cm^3/mol, not accessible volume')
    w = np.ones(3) if method == 5 else weights(beta)
    return float(positive(k, 'k') * vm**(1/3) * np.dot(w, d*d))


def wetting_coordinates(m: Material, beta=BETA):
    """Eq. 10 coordinates in sqrt(MPa*A); multiply by 1e-4 for sqrt(J/cm^2).
    (1 MPa*A = 1e-8 J/cm^2)."""
    return m.hsp * np.sqrt(m.geometry * weights(beta))


def contact_angle(liquid: Material, solid: Material, method=10, beta=BETA, total_only=False):
    """Return angle, unclipped cos(theta), and saturation flag. Eq. 9 or 10.
    total_only is the paper's separate approximation for PS and PP, not default.
    """
    dl, ds = liquid.hsp, solid.hsp
    if method == 10:
        factor = math.sqrt(solid.geometry/liquid.geometry)
    elif method == 9:
        if solid.molar_volume_cm3_mol is None or liquid.molar_volume_cm3_mol is None:
            raise ValueError('Eq. 9 requires physical molar volumes for both phases')
        factor = (solid.molar_volume_cm3_mol/liquid.molar_volume_cm3_mol)**(1/6)
    else: raise ValueError('method must be 9 or 10')
    if total_only:
        numerator = solid.total * liquid.total; denominator = liquid.total**2
    else:
        w = weights(beta); numerator = np.dot(w, ds*dl); denominator = np.dot(w,dl*dl)
    if denominator <= 0: raise ValueError('Liquid HSP norm must be positive')
    raw = float(-1 + 2 * factor * numerator/denominator)
    return dict(angle_deg=math.degrees(math.acos(max(-1., min(1., raw)))), cos_unclipped=raw,
                saturation='complete_wetting' if raw >= 1 else 'nonwetting_limit' if raw <= -1 else 'partial')


def wettability_sphere(solid: Material, angle_deg, beta=BETA):
    """Eq. 10 rearranged: ||q_l-q_s/(1+cos theta)|| <= ||q_s||/(1+cos theta).
    180 degrees has no finite sphere; origin has undefined contact angle.
    """
    angle_deg = float(angle_deg)
    if not 0 <= angle_deg < 180: raise ValueError('Sphere angle must be in [0,180) degrees')
    q = wetting_coordinates(solid,beta)
    center = q/(1+math.cos(math.radians(angle_deg)))
    return center, float(np.linalg.norm(center))


def hsp_from_energy(step, energies, volume, *, timestep_fs=1., window_ps=20.):
    """Eq. 4: sqrt(-mean(E_inter,k)/V). Signed intermolecular energy ONLY.
    Energies in kcal/mol, fixed simulation box in A^3 (NVT). No abs() repair.
    Returns frame count, selected time span and HSPs, not an independence-based SEM.
    """
    step = np.asarray(step,float); e = np.asarray(energies,float); v = np.asarray(volume,float)
    if e.shape != (len(step),3) or len(step)<2 or not np.isfinite(e).all():
        raise ValueError('Expected at least two finite frames of three energies')
    if v.ndim == 0: v = np.full(len(step), float(v))
    if v.shape != step.shape or not np.isfinite(v).all() or np.any(v<=0): raise ValueError('Invalid volumes')
    if not np.allclose(v,v[0],rtol=1e-6,atol=0): raise ValueError('Eq. 4 implementation requires fixed NVT volume')
    mask = last_window(step,timestep_fs,window_ps)
    mean_e = np.mean(e[mask],axis=0)
    if np.any(mean_e > 1e-12): raise ValueError(f'Positive mean intermolecular energy component: {mean_e}; verify energy decomposition')
    d = np.sqrt(np.maximum(0,-mean_e)*KCAL_MOL_A3_TO_MPA/v[0])
    return result_hsp(d,step,mask,timestep_fs, 'signed_energy_eq4') | {'mean_energy_kcal_mol':mean_e.tolist(),'volume_A3':float(v[0])}


def last_window(step,timestep_fs,window_ps):
    if step.ndim != 1 or len(step)<2 or not np.isfinite(step).all() or np.any(np.diff(step)<=0):
        raise ValueError('Steps must be finite and strictly increasing')
    gaps=np.diff(step)
    if not np.allclose(gaps,gaps[0],rtol=1e-7,atol=1e-9): raise ValueError('Use uniformly sampled frames (no missing/repeated steps)')
    t = step*positive(timestep_fs,'timestep_fs')/1000
    window_ps=positive(window_ps,'window_ps')
    if t[-1]-t[0] + 1e-9 < window_ps:
        raise ValueError(f'Only {t[-1]-t[0]:g} ps available; requested {window_ps:g} ps')
    mask=t>t[-1]-window_ps+1e-10  # last duration; exclude left endpoint to avoid counting twice
    if mask.sum()<2: raise ValueError('Fewer than two frames in requested window')
    return mask


def result_hsp(d,step,mask,dt,mode):
    return dict(mode=mode,delta_d=float(d[0]),delta_p=float(d[1]),delta_h=float(d[2]),total=float(np.linalg.norm(d)),
                n_frames=int(mask.sum()),first_step=float(step[mask][0]),last_step=float(step[mask][-1]),timestep_fs=dt)


def hsp_from_sol3(path, timestep_fs=1.,window_ps=20.,mode='rms'):
    """Legacy sol3.txt columns: step,total,d,p,h. RMS approximates Eq.4 ONLY if
    magnitudes derive from negative intermolecular energies at fixed volume.
    Arithmetic mode reproduces the tutorial's direct averaging, not Eq.4.
    Cannot recover signs, missing reciprocal-space energy or force-field errors.
    """
    a=np.loadtxt(path,comments='#',ndmin=2)
    if a.shape[1]!=5 or not np.isfinite(a).all() or np.any(a[:,1:]<0): raise ValueError('Expected 5 finite columns: step total d p h')
    m=last_window(a[:,0],timestep_fs,window_ps)
    if not np.allclose(a[:,1],np.linalg.norm(a[:,2:5],axis=1),rtol=2e-4,atol=2e-4):
        warnings.warn('Total column does not match component norm; ignoring supplied total')
    d=np.sqrt(np.mean(a[m,2:5]**2,axis=0)) if mode=='rms' else np.mean(a[m,2:5],axis=0)
    return result_hsp(d,a[:,0],m,timestep_fs,'legacy_'+mode) | {'warning':'Legacy magnitudes only; signed energy and Ewald consistency are not verifiable from sol3.txt.'}


def sixthpower_mix(ei,si,ej,sj):
    """Class-II sixth-power mixing rule; epsilon kcal/mol, sigma A."""
    ei=float(ei);ej=float(ej);si=positive(si,'sigma_i');sj=positive(sj,'sigma_j')
    if not all(math.isfinite(x) and x>=0 for x in (ei,ej)): raise ValueError('Invalid epsilon')
    den=si**6+sj**6
    return 2*math.sqrt(ei*ej)*si**3*sj**3/den, (den/2)**(1/6)


def mixing_commands(path,style='lj/class2/coul/long',rule='sixthpower'):
    rows=pair_rows(path) if str(path).lower().endswith('.data') else read_rows(path); p={}
    for r in rows:
        i=int(r['atom_type']); e=float(r['epsilon']);s=positive(r['sigma'],'sigma')
        if i<=0 or i in p or e<0 or not math.isfinite(e): raise ValueError('Invalid/duplicate atom type or epsilon')
        p[i]=(e,s)
    if not p: raise ValueError('No atom types')
    ids=sorted(p); lines=[]
    for n,i in enumerate(ids):
        for j in ids[n:]:
            ei,si=p[i];ej,sj=p[j]
            e,s=sixthpower_mix(ei,si,ej,sj) if rule=='sixthpower' else (math.sqrt(ei*ej),(si+sj)/2 if rule=='arithmetic' else math.sqrt(si*sj))
            lines.append(f'pair_coeff {i} {j} {style} {e:.12g} {s:.12g}')
    return '\n'.join(lines)+'\n'


def pair_rows(path):
    """Read diagonal Pair Coeffs section from a LAMMPS data file.
    Only simple two-parameter epsilon/sigma coefficients; refuse other layouts.
    Original file is never edited.
    """
    found=False;rows=[]
    for line in Path(path).read_text().splitlines():
        raw=line.split('#',1)[0].strip()
        if not found:
            if raw=='Pair Coeffs':found=True
            continue
        if not raw:continue
        if not raw[0].isdigit():break
        a=raw.split()
        if len(a)!=3:raise ValueError('Pair Coeffs must be type epsilon sigma; provide a CSV for other styles')
        rows.append(dict(atom_type=a[0],epsilon=a[1],sigma=a[2]))
    if not rows:raise ValueError('No diagonal Pair Coeffs section found; supply a CSV of self parameters')
    return rows


def read_rows(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def materials(path):
    out={}
    for r in read_rows(path):
        name=r['name']; vm=r.get('molar_volume_cm3_mol')
        out[name.casefold()]=Material(name,*(float(r[k]) for k in ('delta_d','delta_p','delta_h','volume_A3','area_A2')),float(vm) if vm else None)
    return out


def find_material(db,name):
    try:return db[name.casefold()]
    except KeyError:raise ValueError(f'Unknown material {name!r}; use list command or supply custom CSV') from None


def geometry_from_xyz(path,probe=1.4,points=8192):
    """Optional numerical accessible surface/volume of expanded atomic spheres.
    XYZ file: element x y z [vdW_radius_A]. Single unwrapped molecule, not bulk.
    Explicit per-atom radii override defaults. Uses exposed Fibonacci quadrature
    and divergence theorem; converges numerically but is not a MAPS replica.
    """
    radii={'H':1.2,'C':1.72,'N':1.54,'O':1.4,'Si':2.1,'F':1.6,'Br':2.,'S':1.8,'Cl':1.75}
    lines=Path(path).read_text().splitlines(); n=int(lines[0]); records=[x.split() for x in lines[2:] if x.strip()]
    if n<=0 or len(records)!=n: raise ValueError('XYZ atom count mismatch')
    pos=[]; rr=[]; elems=[]
    for r in records:
        if len(r) not in (4,5): raise ValueError('XYZ rows: element x y z [radius]')
        elem=r[0].capitalize();elems.append(elem);pos.append([float(x) for x in r[1:4]])
        if len(r)==5:rad=positive(r[4],'atom radius')
        elif elem in radii:rad=radii[elem]
        else:raise ValueError(f'Provide explicit radius for {elem}')
        rr.append(rad)
    p=np.asarray(pos); r=np.asarray(rr)
    if not np.isfinite(p).all():raise ValueError('Nonfinite coordinate')
    if probe=='mean-heavy':
        heavy=[rad for elem,rad in zip(elems,r) if elem!='H']
        if not heavy:raise ValueError('No heavy atoms for mean-heavy probe')
        probe=float(np.mean(heavy))
    else:probe=float(probe)
    if not math.isfinite(probe) or probe<0:raise ValueError('Probe must be nonnegative')
    p=p-p.mean(axis=0);r=r+probe;points=int(points)
    if points<128:raise ValueError('Use at least 128 quadrature points per atom')
    idx=np.arange(points)+0.5;z=1-2*idx/points;phi=math.pi*(3-math.sqrt(5))*idx
    u=np.column_stack((np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z))
    area=volume=0.
    for i,(center,rad) in enumerate(zip(p,r)):
        x=center+rad*u;exposed=np.ones(points,bool)
        for j in np.flatnonzero(np.linalg.norm(p-center,axis=1)<r+rad):
            if i==j:continue
            if np.linalg.norm(p[j]-center)<1e-12 and abs(r[j]-rad)<1e-12:
                if j<i:exposed[:]=False;break
                continue
            exposed &= np.sum((x-p[j])**2,axis=1)>=r[j]**2-1e-12
            if not exposed.any():break
        da=4*math.pi*rad**2/points
        area += da*exposed.sum()
        volume += da*np.sum(np.einsum('ij,ij->i',x[exposed],u[exposed]))/3
    return dict(volume_A3=positive(volume,'accessible volume'),area_A2=positive(area,'accessible area'),probe_A=probe,points_per_atom=points,method='expanded-sphere numerical approximation; check convergence')


def write_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def numeric_exp(x):
    vals=re.findall(r'\d+(?:\.\d+)?',str(x))
    return float(np.mean([float(v) for v in vals])) if vals else None


def metrics(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float);err=y-x
    return dict(n=len(x),MAE=float(np.mean(abs(err))),RMSE=float(np.sqrt(np.mean(err**2))),bias=float(np.mean(err)))


def validate(out):
    """Recalculate paper Table 1 and compare workbook formulas independently.
    All rows retained, flagged discrepancies are never silently corrected.
    """
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    source=read_rows(DATA/'paper_table1.csv');db=materials(DATA/'paper_table1.csv');rows=[]
    for r in source:
        m=find_material(db,r['name']);g=surface_tension(m);exp=numeric_exp(r['experimental_gamma']);reported=float(r['eq7_reported'])
        rows.append(dict(name=m.name,category=r['category'],calculated_total=m.total,reported_total=r['total_reported'],calculated_gamma=g,reported_gamma=reported,experimental_gamma=exp if exp is not None else '',difference_from_reported=g-reported,flag='check source' if abs(g-reported)>0.6 or abs(m.total-float(r['total_reported']))>0.3 else ''))
    write_csv(out/'paper_recalculated.csv',rows)
    v=[r for r in rows if r['experimental_gamma']!='' and r['flag']=='']; allv=[r for r in rows if r['experimental_gamma']!='']
    summary={'paper_gamma_all':metrics([r['experimental_gamma'] for r in allv],[r['calculated_gamma'] for r in allv]),'paper_gamma_unflagged_only':metrics([r['experimental_gamma'] for r in v],[r['calculated_gamma'] for r in v]),'paper_flagged_names':[r['name'] for r in rows if r['flag']]}
    wdb=materials(DATA/'workbook_surface.csv');wr=[]
    for r in read_rows(DATA/'workbook_surface.csv'):
        m=find_material(wdb,r['name']);g=surface_tension(m,alpha=.5041);cached=float(r['eq7_cached']);wr.append(dict(name=m.name,calculated_gamma=g,excel_cached_gamma=cached,difference=g-cached))
    write_csv(out/'workbook_surface_check.csv',wr);summary['workbook_surface_max_abs_difference']=max(abs(r['difference']) for r in wr)
    mix=read_rows(DATA/'workbook_mixing_checks.csv');mixrows=[]
    for r in mix:
        e,s=sixthpower_mix(*(float(r[k]) for k in ('epsilon_i','sigma_i','epsilon_j','sigma_j')))
        mixrows.append(dict(sheet=r['sheet'],i=r['i'],j=r['j'],epsilon=e,sigma=s,epsilon_cached=r['epsilon_cached'],sigma_cached=r['sigma_cached'],epsilon_difference=e-float(r['epsilon_cached']),sigma_difference=s-float(r['sigma_cached'])))
    write_csv(out/'workbook_mixing_check.csv',mixrows);summary['mixing_max_abs_difference']=max(max(abs(r['epsilon_difference']),abs(r['sigma_difference'])) for r in mixrows)
    cdb=materials(DATA/'workbook_contact_materials.csv');cr=[]
    for r in read_rows(DATA/'workbook_contact_experiments.csv'):
        l=find_material(cdb,r['liquid']);s=find_material(cdb,r['substrate']);p=contact_angle(l,s,beta=.6255);cached=r['workbook_cached_angle'];c=float(cached) if cached not in ('','#NUM!') else None
        cr.append(dict(liquid=l.name,substrate=s.name,experimental_angle_deg=float(r['experimental_angle_deg']),predicted_angle_deg=p['angle_deg'],cos_unclipped=p['cos_unclipped'],workbook_cached_angle=cached,difference_from_numeric_cache=p['angle_deg']-c if c is not None else ''))
    write_csv(out/'workbook_contact_check.csv',cr);summary['workbook_contact_vs_experiment']=metrics([r['experimental_angle_deg'] for r in cr],[r['predicted_angle_deg'] for r in cr])
    summary['contact_note']='Uses workbook inputs and consistent Eq.10 b=.6255; individual workbook formula variants differ. #NUM! is not used as a numeric reference.'
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6,5));
    for cat in sorted(set(r['category'] for r in v)):
        g=[r for r in v if r['category']==cat];ax.scatter([r['experimental_gamma'] for r in g],[r['calculated_gamma'] for r in g],label=cat,s=25)
    lim=max(max(r['experimental_gamma'],r['calculated_gamma']) for r in v)*1.05;ax.plot([0,lim],[0,lim],'k--',lw=1);ax.set(xlim=(0,lim),ylim=(0,lim),xlabel='Experimental surface tension (mN/m)',ylabel='Predicted surface tension (mN/m)');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'surface_validation.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,5));
    for sub in sorted(set(r['substrate'] for r in cr)):
        g=[r for r in cr if r['substrate']==sub];ax.scatter([r['experimental_angle_deg'] for r in g],[r['predicted_angle_deg'] for r in g],label=sub,s=25)
    ax.plot([0,180],[0,180],'k--',lw=1);ax.set(xlim=(0,180),ylim=(0,180),xlabel='Experimental contact angle (degrees)',ylabel='Predicted contact angle (degrees)');ax.legend(fontsize=7);fig.tight_layout();fig.savefig(out/'contact_validation.png',dpi=180);plt.close(fig)
    return summary


def plot_spheres(db,solid,output, beta=BETA, angles=(15.,90.),show=False):
    import matplotlib.pyplot as plt
    s=find_material(db,solid);fig=plt.figure(figsize=(9,7));ax=fig.add_subplot(111,projection='3d')
    u=np.linspace(0,2*np.pi,75);v=np.linspace(0,np.pi,45)
    for angle in angles:
        c,r=wettability_sphere(s,angle,beta);xyz=np.array([c[0]+r*np.outer(np.cos(u),np.sin(v)),c[1]+r*np.outer(np.sin(u),np.sin(v)),c[2]+r*np.outer(np.ones_like(u),np.cos(v))]);xyz[:,np.any(xyz<0,axis=0)]=np.nan
        ax.plot_surface(*xyz,alpha=.17,linewidth=0,label=f'{angle:g}°')
    polymers={'PC','PET','PMMA','POM','PP','PS','PTFE','PVA'}
    groups={'spread':[],'partial':[],'dewet':[]}
    for m in db.values():
        if m.name in polymers or m.name == s.name:continue
        a=contact_angle(m,s,beta=beta)['angle_deg'];groups['spread' if a<=15 else 'partial' if a<=90 else 'dewet'].append(wetting_coordinates(m,beta))
    for name,p in groups.items():
        if p:ax.scatter(*np.asarray(p).T,label=name,s=18)
    ax.set(xlabel=r'$\delta_d\sqrt{V_a/S_a}$',ylabel=r'$\delta_p\sqrt{bV_a/S_a}$',zlabel=r'$\delta_h\sqrt{bV_a/S_a}$',title=f'Wettability space — {s.name} (Eq. 10; b={beta:g})');ax.set_xlim(left=0);ax.set_ylim(bottom=0);ax.set_zlim(bottom=0);ax.set_box_aspect((np.diff(ax.get_xlim())[0],np.diff(ax.get_ylim())[0],np.diff(ax.get_zlim())[0]));ax.legend(loc='upper left',fontsize=8);fig.tight_layout();fig.savefig(output,dpi=180)
    if show:plt.show()
    plt.close(fig)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    def dbarg(q):q.add_argument('--data',type=Path,default=DEFAULT_DATA,help='CSV containing material properties')
    q=sub.add_parser('list');dbarg(q)
    q=sub.add_parser('predict');q.add_argument('liquid');q.add_argument('substrate',nargs='?');dbarg(q);q.add_argument('--beta',type=float,default=BETA);q.add_argument('--alpha',type=float,default=ALPHA);q.add_argument('--surface-equation',type=int,choices=(5,6,7),default=7);q.add_argument('--angle-equation',type=int,choices=(9,10),default=10);q.add_argument('--total-only',action='store_true')
    q=sub.add_parser('hsp');q.add_argument('file',type=Path);q.add_argument('--format',choices=('energy','sol3'),default='energy');q.add_argument('--timestep-fs',type=float,default=1);q.add_argument('--window-ps',type=float,default=20);q.add_argument('--legacy-mode',choices=('rms','arithmetic'),default='rms')
    q=sub.add_parser('mix');q.add_argument('file',type=Path);q.add_argument('--style',default='lj/class2/coul/long');q.add_argument('--rule',choices=('sixthpower','arithmetic','geometric'),default='sixthpower')
    q=sub.add_parser('geometry');q.add_argument('xyz',type=Path);q.add_argument('--probe',default='1.4');q.add_argument('--points',type=int,default=8192)
    q=sub.add_parser('sphere');q.add_argument('substrate');dbarg(q);q.add_argument('--beta',type=float,default=BETA);q.add_argument('--output',type=Path,default=Path('wettability.png'));q.add_argument('--show',action='store_true')
    q=sub.add_parser('screen');q.add_argument('substrate');dbarg(q);q.add_argument('--beta',type=float,default=BETA);q.add_argument('--output',type=Path,default=Path('screen.csv'))
    q=sub.add_parser('validate');q.add_argument('--output',type=Path,default=Path('validation_results'))
    a=p.parse_args(argv)
    try:
        if a.command=='list':print('\n'.join(m.name for m in materials(a.data).values()));return
        if a.command=='predict':
            db=materials(a.data);l=find_material(db,a.liquid);r={'liquid':l.name,'total_hsp':l.total,'surface_tension_mN_m':surface_tension(l,a.surface_equation,a.alpha,a.beta),'surface_equation':a.surface_equation,'alpha':a.alpha,'beta':a.beta}
            if a.substrate:r.update(substrate=a.substrate,angle_equation=a.angle_equation,**contact_angle(l,find_material(db,a.substrate),a.angle_equation,a.beta,a.total_only))
            r['input_source']=str(a.data);r['source_notes']=[x.get('source_note','') for x in read_rows(a.data) if x['name'].casefold() in {a.liquid.casefold(),(a.substrate or '').casefold()} and x.get('source_note')]
        elif a.command=='hsp':
            if a.format=='sol3':r=hsp_from_sol3(a.file,a.timestep_fs,a.window_ps,a.legacy_mode)
            else:
                x=read_rows(a.file);r=hsp_from_energy([float(z['step']) for z in x],[[float(z[k]) for k in ('E_disp_kcal_mol','E_polar_kcal_mol','E_hbond_kcal_mol')] for z in x],[float(z['volume_A3']) for z in x],timestep_fs=a.timestep_fs,window_ps=a.window_ps)
        elif a.command=='mix':print(mixing_commands(a.file,a.style,a.rule),end='');return
        elif a.command=='geometry':r=geometry_from_xyz(a.xyz,a.probe,a.points)
        elif a.command=='validate':r=validate(a.output)
        elif a.command=='sphere':plot_spheres(materials(a.data),a.substrate,a.output,a.beta,show=a.show);print(a.output);return
        elif a.command=='screen':
            db=materials(a.data);s=find_material(db,a.substrate);rows=[]
            for m in db.values():
                if m.name in {'PC','PET','PMMA','POM','PP','PS','PTFE','PVA'} or m.name==s.name:continue
                q=contact_angle(m,s,beta=a.beta);rows.append({'liquid':m.name,'substrate':s.name,**q,'surface_tension_mN_m':surface_tension(m,beta=a.beta)})
            write_csv(a.output,sorted(rows,key=lambda x:x['angle_deg']));print(a.output);return
        print(json.dumps(r,indent=2))
    except (ValueError,KeyError,OSError) as exc:p.error(str(exc))

if __name__=='__main__':main()
