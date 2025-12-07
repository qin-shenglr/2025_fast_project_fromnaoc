#HI源绘图“HI_absorption/HI_absorption/fashi_36_3d.fits”

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from astropy.io import fits
from astropy.wcs import WCS

# 绘图参数配置
font = {'size': 12}
plt.rc('font', **font)
mpl.style.use('classic')
plt.rcParams.update({
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.size': 5,
    'ytick.major.size': 5,
    'axes.linewidth': 1.2,
})


# 速度转换函数
def zpix_to_zvel(zpix: float, hdr) -> float:
    return (hdr['CRVAL3'] - hdr['CDELT3'] * (hdr['CRPIX3'] - zpix)) / 1e3


def zvel_to_zpix(zvel: float, hdr) -> float:
    return hdr['CRPIX3'] - (hdr['CRVAL3'] - zvel * 1e3) / hdr['CDELT3']


if __name__ == "__main__":
    # -------------------------- 核心参数（最新更新） --------------------------
    fits_path = "/home/qs/fast_project/data/HI_absorption/HI_absorption/fashi_36_3d.fits"
    target_ra_deg = 78.5847   # 最新赤经（α）
    target_dec_deg = 37.2901  # 最新赤纬（δ）
    vel_start = 187           # 速度轴起始（包含）
    vel_end = 191             # 速度轴结束（左闭右开，包含187-190共4层）
    half_size = 10            # 积分图显示半宽（像素）
    spec_half = 5             # 谱线图空间半宽（5×5像素）
    flip_sign = -1            # 流量符号反转（吸收→发射）

    # -------------------------- 加载HI数据 --------------------------
    with fits.open(fits_path) as hdul:
        hdr = hdul[0].header
        data = hdul[0].data.T  # 维度：(ra, dec, velocity)
        print(f"HI数据维度 (ra, dec, velocity): {data.shape}")
        w = WCS(hdr, naxis=3)

    # -------------------------- 坐标转换（吸收源中心） --------------------------
    mid_vel_z = (vel_start + vel_end - 1) // 2  # 中间速度层（188.5→188）
    mid_vel_km = zpix_to_zvel(mid_vel_z, hdr)
    mid_vel_m = mid_vel_km * 1000  # 转换为m/s
    x_centre, y_centre, _ = w.all_world2pix([[target_ra_deg, target_dec_deg, mid_vel_m]], 0)[0]
    x_cent, y_cent = int(round(x_centre)), int(round(y_centre))
    print(f"吸收源中心像素坐标：(RA={x_cent}, DEC={y_cent})")

    # -------------------------- 验证速度轴范围 --------------------------
    vel_dim = data.shape[2]
    if not (0 <= vel_start < vel_end <= vel_dim):
        raise ValueError(f"速度轴无效！有效范围0~{vel_dim-1}")
    print(f"积分叠加速度轴：{vel_start}~{vel_end-1}（共{vel_end-vel_start}层）")

    # -------------------------- 1. 绘制谱线图（吸收→发射） --------------------------
    # 提取源中心5×5像素区域
    spec_x_min = max(0, x_cent - spec_half)
    spec_x_max = min(data.shape[0], x_cent + spec_half + 1)
    spec_y_min = max(0, y_cent - spec_half)
    spec_y_max = min(data.shape[1], y_cent + spec_half + 1)
    spec_cube = data[spec_x_min:spec_x_max, spec_y_min:spec_y_max, :]
    print(f"谱线图提取空间区域：{spec_cube.shape[0]}×{spec_cube.shape[1]}像素")

    # 计算总谱线（空间叠加）+ 符号反转（吸收→发射）
    total_spectrum = flip_sign * np.nansum(spec_cube, axis=(0, 1))
    # 生成物理速度轴（km/s）
    vel_axis_km = [zpix_to_zvel(i, hdr) for i in range(vel_dim)]

    # 绘图并标记速度范围
    plt.figure(figsize=(10, 5))
    plt.plot(vel_axis_km, total_spectrum, 'k-', linewidth=1.2)
    # 标记187-190对应的物理速度范围
    vel_start_km = zpix_to_zvel(vel_start, hdr)
    vel_end_km = zpix_to_zvel(vel_end - 1, hdr)
    plt.axvspan(vel_start_km, vel_end_km, color='red', alpha=0.2, label='Integrated Range (187-190)')
    plt.xlabel('Velocity (km/s)')
    plt.ylabel('Total Flux (mJy)')  # 此时为反转后的发射线流量
    plt.title('HI Absorption → Emission Spectrum (5×5 Pixels Integrated)')
    plt.legend()
    plt.grid(ls=':', alpha=0.7)
    plt.tight_layout()
    plt.savefig('HI_spectrum_78.5847_37.2901.png', dpi=300)
    plt.close()
    print("HI谱线图（吸收转发射）已保存：HI_spectrum_78.5847_37.2901.png")

    # -------------------------- 2. 绘制积分强度图（吸收→发射） --------------------------
    # 计算积分强度（叠加187-190层）+ 符号反转
    mom0_cube = data[:, :, vel_start:vel_end]
    mom0_map = flip_sign * np.nansum(mom0_cube, axis=2)  # 吸收转发射

    # 截取显示区域
    half_size = min(half_size, x_cent, (data.shape[0]-1)-x_cent, y_cent, (data.shape[1]-1)-y_cent)
    x_min, x_max = x_cent - half_size, x_cent + half_size + 1
    y_min, y_max = y_cent - half_size, y_cent + half_size + 1
    display_map = mom0_map[x_min:x_max, y_min:y_max]
    print(f"积分图显示区域：{display_map.shape[0]}×{display_map.shape[1]}像素")

    # 绘图（坐标轴对齐）
    plt.figure(figsize=(8, 8))
    ax = plt.gca()
    im = ax.imshow(display_map, origin="lower", cmap='viridis', aspect='equal')

    # 坐标轴刻度（原始像素索引）
    ra_ticks = np.arange(x_min, x_max, 2)
    ax.set_xticks(ra_ticks - x_min)
    ax.set_xticklabels(ra_ticks)
    dec_ticks = np.arange(y_min, y_max, 2)
    ax.set_yticks(dec_ticks - y_min)
    ax.set_yticklabels(dec_ticks)

    # 标记吸收源中心
    ax.scatter(x_cent - x_min, y_cent - y_min, color='red', marker='x', s=100, label='Absorption Source Center')

    ax.set_xlabel('RA Pixel Index')
    ax.set_ylabel('DEC Pixel Index')
    ax.set_title(f'HI Moment-0 Map (Velocity Layers: {vel_start}–{vel_end-1}, Absorption→Emission)')
    ax.legend()
    plt.colorbar(im, label='Integrated Flux (mJy·km/s)')  # 反转后的流量单位
    plt.tight_layout()
    plt.subplots_adjust(left=0.15, bottom=0.15, right=0.9, top=0.9)
    plt.savefig('HI_moment0_78.5847_37.2901.png', dpi=300)
    plt.close()
    print("HI积分强度图（吸收转发射）已保存：HI_moment0_78.5847_37.2901.png")