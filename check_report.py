"""从实验 CSV 重算报告中的比较。不读模型、图片或 Word，不需要第三方库。"""
import argparse
import csv
import math
from itertools import product
from pathlib import Path
from statistics import median


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y, label):
    # 兼容 float32 的求和顺序、CSV 的末位舍入以及 CPU/GPU 特征提取差异。
    check(math.isclose(x, y, rel_tol=5e-6, abs_tol=1e-6), f'{label} 不一致，{x} 与 {y}')


def value(s):
    try:
        return float(s)
    except ValueError:
        return s


def verify(out):
    def read(file, *keys):
        with (out / (file + '.csv')).open(encoding='utf-8-sig', newline='') as f:
            rows = [{k: value(v) for k, v in r.items()} for r in csv.DictReader(f)]
        if not keys:
            return rows
        index = {tuple(r[k] for k in keys) if len(keys) > 1 else r[keys[0]]: r for r in rows}
        check(len(rows) == len(index), f'{file} 中有重复记录')
        return index

    scenes = ('city', 'alt')
    extra = ('dusk', 'bridge')
    pairs = [f'{p}_{s}' for p, s in product(scenes, ('monet', 'ukiyoe'))]
    dark = 'sky_dark_20_pct'
    layers = read('anatomy/generator')
    params = sum(int(r['parameters']) for r in layers)
    perm = read('anatomy/permutation')
    check(params == 11378179 and len(perm) == 12, '生成器参数量或置换次数')
    check(all(r['feature_relative_sq'] > 0 and r['gram_max_abs'] < 1e-10 for r in perm), 'Gram 置换')
    print(f'表 2–3  生成器共 {params:,} 个参数，两图共 {len(perm)} 组空间置换均保持 Gram。')

    trace = read('trace', 'name', 'step')
    weights = {'weak': (1, 0), 'nst': (5, 0), 'strong': (25, 0), 'edge': (5, 2)}
    for (name, step), r in trace.items():
        w, g = weights[name.split('_')[-1]]
        total = r['content'] + w*r['style'] + .2*r['tv'] + g*r['gradient']
        close(total, r['total'], f'{name} 第 {step:g} 步')
    grad = read('gradients/gradients', 'name', 'step')
    check(len(trace) == 256 and len(grad) == 64, '损失或梯度轨迹不全')
    for key, r in grad.items():
        t = trace[key]
        for field, expected in [('content', t['content']), ('style_weighted', 5*t['style']),
                                ('tv_weighted', .2*t['tv']), ('total', t['total'])]:
            close(r[field], expected, f'{key} 的 {field}')
        # 从三个范数及两两夹角恢复合向量长度。内容梯度为 0 时余弦留空。
        c, s, v = (r[k] for k in ('norm_content', 'norm_style_weighted', 'norm_tv_weighted'))
        check((r['cos_content_style'] == '') == (c == 0), f'{key} 零梯度')
        sq = (c*c + s*s + v*v + 2*c*s*(r['cos_content_style'] or 0)
              + 2*c*v*(r['cos_content_tv'] or 0) + 2*s*v*r['cos_style_tv'])
        close(math.sqrt(sq), r['norm_total'], f'{key} 总梯度范数')
        check(r['sum_relative_error'] < 1e-5 and not r['max_png_delta'], f'{key} 梯度或快照')
    ratios = [grad[p+'_nst', 30]['norm_style_weighted']/grad[p+'_nst', 30]['norm_content'] for p in pairs]
    print('表 4–5  256 条损失、64 条梯度。第 30 步风格与内容梯度之比按表序为',
          '、'.join(f'{x:.2f}' for x in ratios))

    m = read('metrics', 'name')
    scale = read('scale', 'name', 'sigma_px')
    for (name, sigma), r in scale.items():
        if sigma == 1:
            close(r['detail_cos'], m[name]['detail_cos'], name)
    wins = [sum(scale[p+'_gan', s]['detail_cos'] > scale[p+'_nst', s]['detail_cos']
                for p in pairs) for s in (.5, 1, 2, 3)]
    check(wins == [4, 4, 2, 1], '尺度排序')
    check([p for p in pairs if m[p+'_gan']['content_cos'] <= m[p+'_nst']['content_cos']]
          == ['alt_ukiyoe'], '全图内容排序')
    times = read('timings')
    speed = []
    for p in pairs:
        d = 'dist_' + p.split('_')[1]
        gan, nst, edge = (m[p+'_'+k] for k in ('gan', 'nst', 'edge'))
        check(gan[d] > nst[d] and edge['detail_cos'] > nst['detail_cos'], p)
        weak, strong = m[p+'_weak'], m[p+'_strong']
        if p.startswith('city'):
            check(weak[d] > strong[d] and weak['detail_cos'] > strong['detail_cos'], p+' 权重')
        a, b = ([r['seconds'] for r in times if r['name'] == p+'_'+k] for k in ('gan', 'nst'))
        check(len(a) == 10 and len(b) == 1, p+' 计时')
        speed.append(b[0]/median(a))
    refs = read('reference')
    for r in refs:
        close(r['d_gan'] - r['d_nst'], r['gan_minus_nst'], r['reference'])
        if r['role'] == 'nst_target':
            for k in ('gan', 'nst', 'edge'):
                close(r['d_'+k], m[f"{r['photo']}_{r['style']}_{k}"]['dist_'+r['style']], k)
    held = [r for r in refs if r['role'] == 'evaluation_only']
    check(len(held) == 8 and [r['reference'] for r in held if r['d_gan'] <= r['d_nst']] == ['ejiri']*2,
          '更换评价画后的排序')
    print(f'表 6–8  各尺度 GAN 的 E 领先组数为 {wins}，新参考画 NST 更近 6/8 组。'
          f'本次记录 NST 与 GAN 耗时比为 {min(speed):.1f} 至 {max(speed):.1f}。')

    norm = read('norm_control', 'scene', 'path', 'region')
    groups = read('anatomy/groups', 'scene', 'encoder', 'residual', 'decoder')
    sky = read('sky_regions', 'name', 'region')
    for p in scenes:
        for area in ('near', 'far'):
            raw, live, frozen = (norm[p, k, area] for k in ('native', 'explicit', 'frozen'))
            check(live['base_max_to_native'] < .001, '归一化公式')
            close(raw['base_dark_pct'], sky[p+'_ukiyoe_gan', area][dark], p+' 原始暗点')
            for bit, r in enumerate((frozen, live)):
                close(groups[p, bit, bit, bit][area+'_mae'], r['out_mae'], p+' 统计量')
        for k in ('native', 'explicit', 'frozen'):
            check(norm[p, k, 'far']['in_max'] == 0, p+' 远端输入')
        check(norm[p, 'frozen', 'far']['out_max'] == 0 and norm[p, 'native', 'far']['out_mae'] > 0
              and norm[p, 'frozen', 'near']['out_mae'] > 0, p+' 远端对照')
        check(m[p+'_ukiyoe_select'][dark] < m[p+'_ukiyoe_gan'][dark], p+' 选择性平滑')
    print('表 9–10  复用统计量后远端最大差为 0，近端仍有变化。两张主图选择性平滑后暗点减少。')

    new = read('transfer', 'name')
    blend = read('blend/blend', 'scene', 'method')
    for p in scenes + extra:
        for k in ('gan', 'select'):
            close(blend[p, k][dark], (m if p in scenes else new)[p+'_ukiyoe_'+k][dark], p+' 回贴基准')
        peaks = []
        for k in ('hard', 'soft4', 'soft8', 'soft16'):
            r = blend[p, k]
            check(r['outside_rgb_max'] == r['subject_rgb_mae'] == r['far_or_cloud_rgb_mae'] == 0
                  and 0 < r['changed_pixels'] <= r['allowed_pixels'], p+' 回贴保护区')
            peaks.append(r['peak_mix_luma'])
        check(peaks == sorted(peaks, reverse=True), p+' 过渡峰值')
    print('表 11–12  四场景共 16 组局部回贴均保持框外像素，羽化加宽时过渡峰值下降。')

    additional = []
    for variant in ('box0','box4','line0'):
        data = read('regions/'+variant+'_trace', 'photo', 'step')
        check(len(data) == 32 and all((p,180) in data for p in scenes), variant+' 优化记录')
        additional.extend(data.values())
    for r in read('regions/trace') + read('regions/contour_trace') + additional:
        local = 0 if r.get('model') == 'half' else 1.25
        total = r['content'] + 2.5*r['global'] + local*(r['sky_target'] + r['water_target']) + .2*r['tv']
        close(total, r['total'], '分区损失')
    reg = read('regions/contours', 'photo', 'model')
    for key, r in read('regions/evaluation', 'photo', 'model').items():
        for field in ('sky_dark_pct', 'wave_distance', 'detail_e'):
            close(r[field], reg[key][field], str(key))
    for p in scenes:
        base, half, pair, swap, line = (reg[p, k] for k in ('nst','half','paired','swapped','contour'))
        close(base['sky_dark_pct'], m[p+'_ukiyoe_nst'][dark], p+' 分区基准')
        for k in ('sky_dark_pct', 'wave_distance'):
            check(pair[k] < base[k] < half[k] < swap[k], p+' 分区对照')
        check(pair['far_dark_pct'] > line['far_dark_pct'] and pair['sky_dark_pct'] < line['sky_dark_pct'],
              p+' 轮廓版')
    print('表 13–14  分区对应优于对调。沿轮廓后两张照片均为远端暗点减少、主框暗点增多。')

    boundary = read('regions/boundary', 'photo', 'model')
    for p in scenes:
        check(len({(boundary[p,k]['x'],boundary[p,k]['top'],boundary[p,k]['bottom'])
                   for k in ('box0','box4','line0','contour')})==1, '图 23 位置')
        close(boundary[p,'contour']['sky_dark_pct'],reg[p,'contour']['sky_dark_pct'],'表 14 与图 23')
        for k in ('box0','box4','line0','contour'):
            r = boundary[p,k]
            size = (r['bottom']-r['top'])*16
            check(size==r['n_per_side'] and size>0, '图 23 分母')
            for side in ('inside', 'outside'):
                close(r[side]*100/size,r[side+'_pct'], '图 23 暗点率')
            close(100*abs(r['inside']-r['outside'])/size,r['abs_gap_pp'], '图 23 差值')
        print('图 23 ',p,'旧边界两侧暗点率绝对差（百分点）',
              [round(boundary[p,k]['abs_gap_pp'],2) for k in ('box0','box4','line0','contour')])

    counts = read('anatomy/counts', 'scene', 'method', 'region', 'level')
    for p in extra:
        a, b = (new[p+'_ukiyoe_'+k] for k in ('gan', 'nst'))
        check(a['detail_sigma1'] > b['detail_sigma1'] and a['detail_sigma3'] < b['detail_sigma3'], p+' E')
        for k in ('gan', 'select'):
            close(counts[p,k,'original',20]['percent'], new[p+'_ukiyoe_'+k][dark], p+' 天空框')
    for key, r in counts.items():
        close(100*r['dark']/r['n'], r['percent'], str(key))
    a, b = (counts['dusk', k, 'excluding_landmark', 20] for k in ('gan', 'select'))
    check(a['n'] == b['n'] == (95-18)*58 and a['dark'] < b['dark'], '剔除主体重叠区')
    delta = [int(counts['dusk','select','original',t]['dark'] - counts['dusk','gan','original',t]['dark'])
             for t in (12,20,30)]
    check(delta == [-17,10,21], '暮色天空阈值')
    print(f'表 15–16  两张新图随尺度改变均反转。暮色天空阈值 12、20、30 时暗点数变化为 {delta}。')
    trimmed = [int(counts['dusk','select','excluding_landmark',t]['dark'] -
                   counts['dusk','gan','excluding_landmark',t]['dark']) for t in (12,20,30)]
    check(trimmed == [7,17,22] and delta[0]-trimmed[0] == -24, '表 16 框重叠的影响')
    print(f'去掉重叠的 18 列后，三个变化量为 {trimmed}，阈值 12 的方向发生反转。')
    check(round(blend['city','select']['subject_rgb_mae'],3)==4.769, '游船框 RGB 平均绝对差')
    feather = blend['city','soft8']
    close(feather['sky_dark_20_pct'], 100*77/19032, '图 24 局部回贴的取舍')
    for k, expected in (('line0',4),('contour',18)):
        row = boundary['city',k]
        check(row['inside']+row['outside']==expected, '旧边界暗点总数')
    roof = read('regions/roof','scene','variant','height')
    check(len(roof)==24,'表 17 样本数')
    for p in scenes:
        for h in (5,10,20,30):
            ref = roof[p,'original',h]
            for k in ('original','line0','contour'):
                r = roof[p,k,h]
                check(r['n_each']==h*(r['x1']-r['x0']) and
                      all(r[q]==ref[q] for q in ('x0','x1','roof_y')), '表 17 取样位置')
                close(r['near_mean']-r['far_mean'],r['near_minus_far'], '表 17 带间亮度差')
                close(r['near_minus_far']-ref['near_minus_far'],r['adjusted'], '表 17 扣除原片')
    check(roof['city','contour',20]['adjusted'] < 0 < roof['alt','contour',20]['adjusted'],
          '同一建筑两种视角的带间亮度变化')
    print('表 17  柔化后，20 像素带的校正亮度差（游船、塔景）',
          [round(roof[p,'contour',20]['adjusted'],2) for p in scenes])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent/'results')
    try:
        verify(parser.parse_args().out)
    except (ValueError, KeyError, OSError, ArithmeticError) as error:
        raise SystemExit(f'未通过，请核对 {error}')
    print('CSV 复核通过。此检查不重新生成图片，也不评价画面美感。')
