"""Group the photos by person / recording session -> data/groups.csv (needs the photos, which are not in this repo).

Why: most photos are frames cut from a few webcam videos. Neighbouring frames of one video are
almost the same picture, and the 2025 train / validation / test split was made frame by frame,
so the test photos include frames of the same people (often the same video) as the training
photos. To measure accuracy on people the model has never seen, photos of one person must stay
on the same side of the split (scripts/group_cv.py).

How:
  1. Each photo -> 32x32 colour thumbnail of the picture area (letterbox padding cut off),
     each colour channel normalised to mean 0 / std 1 (so brightness changes do not matter).
  2. Two photos are linked when the correlation of their thumbnails is >= 0.6; the linked
     sets (connected components) are the first groups.
  3. Groups with fewer than 10 photos join the group they are most similar to.
  4. Groups that show the same person in other clothes or rooms were merged by eye
     (MERGE below). Merging too much is harmless here (a group only gets bigger);
     splitting one person over two groups is what would leak.

    python scripts/find_groups.py --photos path/to/output_images [--show]
        [--sources posture_correction_v4=path/to/set1 forward_head=path/to/set2]

With --sources, each photo also gets the name of the downloaded dataset that holds a nearly
identical picture (thumbnail correlation >= 0.98), or 'other' if none of them does.
Also writes results/groups_summary.md (groups per split, sources, near-duplicate counts).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ergoneck.data import TRAIN_PARTS  # noqa: E402

THRESHOLD = 0.6
MIN_SIZE = 10
# Each inner list: photos (split, file name) whose groups show the same person -> one group.
MERGE = [
    # one person in five rooms / outfits (front view)
    [('train', 'front_normal (617).jpg'), ('train', 'front_normal (636).jpg'), ('train', 'front_normal (750).jpg'),
     ('train', 'front_normal (775).jpg'), ('train', 'front_normal (789).jpg')],
    # young men in similar rooms; one person clearly appears in two of these groups and the
    # others could not be told apart with certainty, so all four are kept together
    [('train', 'front_nnormal (1).jpg'), ('train', 'front_normal (26).jpg'), ('train', 'left_nnormal (1).jpg'),
     ('train', 'front_nnormal (15).jpg')],
]


def photo_path(photos, split, image, label):
    if split == 'train':
        return photos / '320_320' / image.split('_')[0] / label / image
    return photos / ('testdata320' if split == 'test' else 'vaild_320') / image


def thumbnail(path, size=32):
    import cv2
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rows, cols = np.where(gray.max(1) > 12)[0], np.where(gray.max(0) > 12)[0]
    img = img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    s = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1, 3)
    return ((s - s.mean(0)) / (s.std(0) + 1e-6)).ravel()


def all_photos():
    parts = [pd.read_csv(ROOT / 'data' / 'raw' / f'{p}.csv')[['image', 'label']].assign(split='train') for p in TRAIN_PARTS]
    parts += [pd.read_csv(ROOT / 'data' / f'{s}.csv')[['image', 'label']].assign(split=s) for s in ('valid', 'test')]
    return pd.concat(parts, ignore_index=True)


def main():
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--photos', type=Path, required=True, help='the output_images folder (letterboxed 320x320 photos)')
    ap.add_argument('--show', action='store_true', help='print every first group with its key photo, write nothing')
    ap.add_argument('--sources', nargs='*', default=[], metavar='NAME=FOLDER', help='downloaded datasets to match against')
    args = ap.parse_args()

    df = all_photos()
    S = np.stack([thumbnail(photo_path(args.photos, r.split, r.image, r.label)) for r in df.itertuples()])
    C = S @ S.T / S.shape[1]
    _, comp = connected_components(csr_matrix(C >= THRESHOLD), directed=False)

    # small groups join their most similar big group
    sizes = np.bincount(comp)
    big = np.flatnonzero(sizes >= MIN_SIZE)
    for c in np.flatnonzero(sizes < MIN_SIZE):
        members = np.flatnonzero(comp == c)
        score = [C[np.ix_(members, np.flatnonzero(comp == b))].max() for b in big]
        comp[members] = big[int(np.argmax(score))]

    key = {(r.split, r.image): comp[i] for i, r in enumerate(df.itertuples())}
    if args.show:
        for c in pd.Series(comp).value_counts().index:
            m = df[comp == c]
            first = m.iloc[0]
            print(f"size {len(m):4d}  key ({first.split!r}, {first.image!r})  views {m.image.str.split('_').str[0].where(m.image.str.contains('_'), 'side?').value_counts().to_dict()}")
        return
    for names in MERGE:
        target = key[names[0]]
        for n in names[1:]:
            comp[comp == key[n]] = target

    order = pd.Series(comp).value_counts().index  # G1 = largest
    gid = {c: f'G{i + 1}' for i, c in enumerate(order)}
    out = df[['split', 'image', 'label']].copy()
    out['group'] = [gid[c] for c in comp]
    out['view'] = np.where(out['image'].str.startswith('front'), 'front', 'side')

    # which downloaded dataset holds a nearly identical picture
    if args.sources:
        best = np.full(len(out), -1.0)
        name = np.array(['other'] * len(out), dtype=object)
        for spec in args.sources:
            label, folder = spec.split('=', 1)
            thumbs = []
            for p in Path(folder).rglob('*'):
                if p.suffix.lower() in ('.jpg', '.jpeg', '.png'):
                    try:
                        thumbs.append(thumbnail(p))
                    except Exception:  # unreadable file
                        pass
            corr = (S @ np.stack(thumbs).T / S.shape[1]).max(1)
            better = (corr >= 0.98) & (corr > best)
            best[better] = corr[better]
            name[better] = label
        out['source'] = name

    out.drop(columns=['view']).to_csv(ROOT / 'data' / 'groups.csv', index=False)

    # summary for the README
    is_train = (out['split'] == 'train').to_numpy()
    by_split = pd.crosstab(out['group'], out['split']).reindex(columns=['train', 'valid', 'test'], fill_value=0)
    L = ['# 사진 묶음 요약 (scripts/find_groups.py)\n', '## 묶음별 사진 수\n', '```', by_split.to_string(), '```']
    if 'source' in out:
        L += ['\n## 출처 × 시점\n', '```', pd.crosstab(out['source'], out['view']).to_string(), '```',
              '\n## 묶음 × 출처\n', '```', pd.crosstab(out['group'], out['source']).to_string(), '```']
    L.append('\n## 검증·시험 사진 중 학습에 거의 같은 사진이 있는 수 (썸네일 상관 기준)\n')
    for split in ('valid', 'test'):
        m = (out['split'] == split).to_numpy()
        top = C[np.ix_(m, is_train)].max(1)
        L.append(f'- {split} {m.sum()}장: 0.98 이상 {(top >= 0.98).sum()}장, 0.95 이상 {(top >= 0.95).sum()}장, '
                 f'0.90 이상 {(top >= 0.90).sum()}장')
    text = '\n'.join(L) + '\n'
    (ROOT / 'results' / 'groups_summary.md').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
