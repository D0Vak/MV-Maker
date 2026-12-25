"""キーとコード進行の解析（MV-Maker用）。

audio_analyzer.py がテンポ・ビート・エネルギーを取るのに対して、
こちらはクロマ（音名ごとの強さ）からキーとコードを推定する。
ミックス済み音源からの推定なので、骨格の近似として使う。

使い方:  python chord_analyzer.py 曲.m4a
しくみ（ざっくり）:
  1. 曲を0.5秒ずつに区切り、各区間で「12の音名（C, C#, ... B）がどれだけ鳴っているか」を数える（クロマ）
  2. 曲全体の平均クロマを、メジャー/マイナーの「よく使う音の形」（Krumhansl のキープロファイル）と
     比べて、一番似ているものをキーにする
  3. 各区間のクロマを、コードの形（例: C = C,E,G）と比べて一番近いコードを選ぶ。
     低い音（ベース）がルートと一致すると点数を足す
  4. 同じコードが続く区間をまとめ、キーから見た度数（I, vi, ♭VII など）を付ける
"""
import numpy as np
import librosa

NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
QUALITIES = [('', [0, 4, 7]), ('m', [0, 3, 7]), ('7', [0, 4, 7, 10]),
             ('m7', [0, 3, 7, 10]), ('maj7', [0, 4, 7, 11])]

# キーの主音からの半音の数 → 度数の数字。マイナーキーは自然短音階を基準に書く（Am で G は VII）
ROMAN_MAJOR = ['I', '♭II', 'II', '♭III', 'III', 'IV', '♯IV', 'V', '♭VI', 'VI', '♭VII', 'VII']
ROMAN_MINOR = ['I', '♭II', 'II', 'III', '♯III', 'IV', '♯IV', 'V', 'VI', '♯VI', 'VII', '♯VII']


def degree_name(root, quality, key_root, key_minor):
    """コードのルートと種類 → キーから見た度数。例: キーC で Am7 → 'vi7'、キーAm で G → 'VII'."""
    roman = (ROMAN_MINOR if key_minor else ROMAN_MAJOR)[(root - key_root) % 12]
    if quality.startswith('m') and not quality.startswith('maj'):
        roman = roman.lower()  # マイナーのコードは小文字
    suffix = {'': '', 'm': '', '7': '7', 'm7': '7', 'maj7': 'maj7'}[quality]
    return roman + suffix


def _templates():
    out = []
    for root in range(12):
        for quality, intervals in QUALITIES:
            v = np.zeros(12)
            for iv in intervals:
                v[(root + iv) % 12] = 1
            out.append({'name': NAMES[root] + quality, 'root': root, 'quality': quality,
                        'vec': v / np.linalg.norm(v)})
    return out


def _smooth(best):
    """1区間だけ違うコードが挟まったら、前後に合わせる（両隣が同じときだけ）."""
    out = best.copy()
    for i in range(1, len(best) - 1):
        if best[i - 1] == best[i + 1] != best[i]:
            out[i] = best[i - 1]
    return out


class ChordAnalyzer:
    @staticmethod
    def analyze(audio_path, segment_sec=0.5):
        y, sr = librosa.load(audio_path, sr=22050, mono=True)
        hop = 512
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
        # 低域のクロマをベースのルート推定に使う
        bass_chroma = librosa.feature.chroma_cqt(
            y=y, sr=sr, hop_length=hop, fmin=librosa.note_to_hz('C1'), n_octaves=3)
        rms = librosa.feature.rms(y=y, hop_length=hop)[0]
        frames_per_seg = max(1, int(segment_sec * sr / hop))
        n_seg = chroma.shape[1] // frames_per_seg
        if n_seg < 3:
            raise ValueError('曲が短すぎて解析できません')
        seg = lambda a, i: a[..., i * frames_per_seg:(i + 1) * frames_per_seg].mean(axis=-1)
        seg_chroma = np.array([seg(chroma, i) for i in range(n_seg)])
        seg_bass = np.array([seg(bass_chroma, i) for i in range(n_seg)])
        seg_rms = np.array([seg(rms, i) for i in range(n_seg)])
        seg_chroma = seg_chroma / (seg_chroma.sum(axis=1, keepdims=True) + 1e-9)
        seg_bass = seg_bass / (seg_bass.sum(axis=1, keepdims=True) + 1e-9)
        loud = seg_rms > np.percentile(seg_rms, 40)  # 静かな所（無音・フェード）は使わない
        avg = seg_chroma[loud].mean(axis=0)

        best_key = None
        for root in range(12):
            for profile, label, minor in [(MAJ, 'major', False), (MIN, 'minor', True)]:
                score = np.corrcoef(avg, np.roll(profile, root))[0, 1]
                if best_key is None or score > best_key['score']:
                    best_key = {'name': f'{NAMES[root]} {label}', 'root': root,
                                'minor': minor, 'score': float(score)}

        templates = _templates()
        tmat = np.array([t['vec'] for t in templates])
        roots = np.array([t['root'] for t in templates])
        scores = seg_chroma @ tmat.T + 0.6 * seg_bass[:, roots]
        smooth = _smooth(scores.argmax(axis=1))
        runs = []
        for i, v in enumerate(smooth):
            if not loud[i]:
                continue
            t = templates[v]
            if runs and runs[-1]['chord'] == t['name']:
                runs[-1]['end_sec'] = (i + 1) * segment_sec
            else:
                runs.append({'chord': t['name'], 'root': t['root'], 'quality': t['quality'],
                             'degree': degree_name(t['root'], t['quality'],
                                                   best_key['root'], best_key['minor']),
                             'start_sec': i * segment_sec, 'end_sec': (i + 1) * segment_sec})
        runs = [r for r in runs if r['end_sec'] - r['start_sec'] >= segment_sec * 2]
        # 短い区間を捨てたあと、隣どうしが同じコードになったらつなげる
        merged = []
        for r in runs:
            if merged and merged[-1]['chord'] == r['chord']:
                merged[-1]['end_sec'] = r['end_sec']
            else:
                merged.append(dict(r))
        counts = {}
        for r in merged:
            counts[r['chord']] = counts.get(r['chord'], 0) + (r['end_sec'] - r['start_sec'])
        top = sorted(counts.items(), key=lambda kv: -kv[1])[:6]
        degree_of = {r['chord']: r['degree'] for r in merged}
        return {'key': best_key, 'chord_runs': merged,
                'top_chords': [name for name, _ in top],
                'top_degrees': [degree_of[name] for name, _ in top]}


if __name__ == '__main__':
    import sys, json
    print(json.dumps(ChordAnalyzer.analyze(sys.argv[1]), ensure_ascii=False, indent=2))
