# 双卡 Ampere（RTX 3080 20GB）P2P 驱动、大页与系统调优完整指南

> 本指南提供在双魔改 **RTX 3080 20GB**（Ampere `sm_86`，Ubuntu Linux）上复现 **`50.86 GB/s` PCIe 4.0 P2P**、`72 × 1 GiB` 静态大页、`240W` 帕累托功耗墙与 `0 Xid / 0 AER` 稳定运行的全套步骤，并附带一键安全回退脚本。

---

## 工作原理解析

传统消费卡 P2P 方案常依赖 *Static BAR1*（需把 BAR1 扩到 ≥ 显存容量），而通用多卡引擎调用 `cudaDeviceEnablePeerAccess()` 会将全部模型权重急切映射进 BAR1，在原生 `256 MiB BAR1` 上直接爆 OOM。

`strata-ampere` 通过两层解耦彻底规避该限制：

1. **驱动层（Dynamic BAR1 + `align3` 2 MiB 对齐）**：按需为 peer 分配动态开 2 MiB 对齐的 BAR1 窗口，**原生 `256 MiB BAR1` 即可直接工作**；若宿主机已通过 ReBAR 扩到 `32 GiB BAR1`（如同时跑 ComfyUI 等应用），请将驱动设为原生 Static BAR1 模式（关闭 `RMForceStaticBar1=0`）即可直接兼容。
2. **引擎层（`TpComm` VMM 选择性映射 + 1-Hop Push-Write）**：不调用进程级 `cudaDeviceEnablePeerAccess()`，改用 CUDA Driver VMM API 仅将通信缓冲区开放给对端 GPU（权重与 KV 占 **0 字节** BAR1），并通过 `st.global.wt` 单向推送 + 对端 VRAM Flag + `__nanosleep(64)` 屏障彻底消灭慢速 PCIe P2P 远端读。

---

## Step 0：前置检查与安全备份

以 Ubuntu + 驱动 **`595.99.02`** 为例（**开源内核模块版本必须与系统已安装的用户态驱动版本完全一致**）：

```bash
# 1. 确认内核、头文件、用户态驱动版本、GSP 固件与 Secure Boot 状态
uname -r
ls -d /lib/modules/$(uname -r)/build
nvidia-smi --query-gpu=driver_version --format=csv,noheader
ls -lh /lib/firmware/nvidia/595.99.02/gsp_ga10x.bin
mokutil --sb-state   # 必须为 disabled（或自行签名模块）

# 2. 确认 initramfs 未打包 nvidia.ko（确保异常重启可干净进 SSH）
lsinitramfs /boot/initrd.img-$(uname -r) | grep -E 'nvidia\.ko|gpu_unlock'

# 3. 备份原版驱动模块与 GRUB 配置
sudo mkdir -p /root/backup-nvidia-595
sudo cp -a /lib/modules/$(uname -r)/updates/dkms/nvidia*.ko /root/backup-nvidia-595/ 2>/dev/null || \
  sudo cp -a $(modinfo -n nvidia nvidia-uvm nvidia-modeset nvidia-drm nvidia-peermem) /root/backup-nvidia-595/
sudo cp -a /etc/default/grub /root/backup-nvidia-595/grub.orig
```

---

## Step 1：配置 `72 × 1 GiB` 静态大页 + `iommu=pt`

> 适用于 **128 GB** 宿主机内存（锁定 `71.73 GiB` 冷专家池后仍余 ~20+ GiB 系统内存）。若内存不足 96 GB，请跳过 `hugepagesz=1G`，仅保留 `iommu=pt`。

```bash
# 若之前配置过 2M 静态大页，先移除避免叠加爆内存
sudo rm -f /etc/sysctl.d/99-strata-hugepages.conf

# 编辑 /etc/default/grub，在 GRUB_CMDLINE_LINUX_DEFAULT 中加入：
# hugepagesz=1G hugepages=72 iommu=pt
# （保留原有的 gpu_unlock.targets=... 等参数）
sudo nano /etc/default/grub
sudo update-grub
sudo reboot
```

重启验证：

```bash
dmesg | grep -E "HugeTLB|iommu: Default|gpu_unlock: unlocked"
grep -E "Hugetlb|MemAvailable" /proc/meminfo
# 预期：Hugetlb: 75497472 kB（72 GiB），MemAvailable > 18 GiB
```

---

## Step 2：编译动态 BAR1 P2P 开源内核模块

仓库已内置面向 `595.99.02` 的完整补丁 [patches/nvidia-open-595.99.02-dynbar1-p2p.patch](../patches/nvidia-open-595.99.02-dynbar1-p2p.patch)：

```bash
git clone https://github.com/zongxinqian/strata-ampere.git
STRATA_DIR=$(pwd)/strata-ampere

sudo mkdir -p /root/nv-open-p2p && cd /root/nv-open-p2p
sudo git clone --depth 1 --branch 595.99.02 \
  https://github.com/NVIDIA/open-gpu-kernel-modules.git open-595.99.02

cd /root/nv-open-p2p/open-595.99.02
sudo git apply --verbose "$STRATA_DIR/patches/nvidia-open-595.99.02-dynbar1-p2p.patch"
sudo make modules -j$(nproc) SYSSRC=/lib/modules/$(uname -r)/build

modinfo kernel-open/nvidia.ko | grep -E "version|vermagic|license"
```

---

## Step 3：免覆盖热加载试跑（失败直接重启即可还原）

```bash
# 1. 停止所有占用 GPU 的服务
sudo systemctl stop strata@iq3_s gpu-arbiter-watchdog gpu-exporter nvidia-persistenced 2>/dev/null || true
sudo nvidia-smi -pm 0 2>/dev/null || true
sleep 2

# 2. 卸载现有模块并确认已清空
sudo rmmod nvidia_drm nvidia_modeset nvidia_uvm nvidia_peermem nvidia 2>/dev/null || true
lsmod | grep -E '^nvidia'   # 必须无输出

# 3. 加载依赖密码学与 DRM 模块
sudo modprobe ecc ecdh_generic drm drm_kms_helper video

# 4. 临时加载编译好的 595.99.02 动态 BAR1 P2P 模块
KO=/root/nv-open-p2p/open-595.99.02/kernel-open
sudo insmod $KO/nvidia.ko NVreg_EnableResizableBar=0
sleep 1
sudo rmmod nvidia_drm nvidia_modeset nvidia_uvm 2>/dev/null || true
sudo insmod $KO/nvidia-uvm.ko uvm_disable_hmm=1
sudo insmod $KO/nvidia-modeset.ko
sudo insmod $KO/nvidia-drm.ko

# 5. 验证 P2P 拓扑与内核健康
nvidia-smi topo -p2p r
nvidia-smi topo -p2p w
# 预期 GPU0 <-> GPU1 读写均为 OK，dmesg 零 Xid / 零 AER
dmesg | tail -n 20
```

---

## Step 4：持久化安装 + 一键回退脚本

```bash
KVER=$(uname -r)
KO=/root/nv-open-p2p/open-595.99.02/kernel-open

sudo mkdir -p /lib/modules/$KVER/updates/p2p
sudo install -m 0644 $KO/nvidia*.ko /lib/modules/$KVER/updates/p2p/

sudo tee /etc/depmod.d/p2p.conf >/dev/null <<EOF
override nvidia $KVER updates/p2p
override nvidia-uvm $KVER updates/p2p
override nvidia-modeset $KVER updates/p2p
override nvidia-drm $KVER updates/p2p
override nvidia-peermem $KVER updates/p2p
EOF

sudo tee /etc/modprobe.d/zz-nvidia-p2p.conf >/dev/null <<'EOF'
options nvidia NVreg_EnableResizableBar=0
options nvidia-uvm uvm_disable_hmm=1
EOF

sudo tee /usr/local/sbin/nvidia-p2p-rollback.sh >/dev/null <<EOF
#!/usr/bin/env bash
set -euo pipefail
rm -f /etc/depmod.d/p2p.conf /etc/modprobe.d/zz-nvidia-p2p.conf
depmod -a $KVER
echo "已回退至原版驱动，请执行 sudo reboot 生效。"
EOF
sudo chmod +x /usr/local/sbin/nvidia-p2p-rollback.sh

sudo depmod -a $KVER
sudo reboot
```

> **随时回退原版驱动**：`sudo /usr/local/sbin/nvidia-p2p-rollback.sh && sudo reboot`

---

## Step 5：系统级低抖动调优（功耗墙、ACS、DMA Latency）

```bash
# 1. 240W 帕累托功耗墙 + 显存 +1800 / 核心 +120 + PCIe MRRS 4096B + THP
sudo python3 scripts/ampere-oc-power.py \
  --mem-offset 1800 --gpc-offset 120 --power-limit 240 \
  --pcie-mrrs 4096 --thp-defrag defer+madvise

# 2. 关闭两张 GPU 上游 PCIe Root Port 的 ACS（先用 lspci -tv 确认总线号与 ACS 偏移）
lspci -tv | grep -iE '3080|NVIDIA'
sudo setpci -s 00:01.1 2a6.w=0000
sudo setpci -s 40:03.1 2a6.w=0000

# 3. 锁定 /dev/cpu_dma_latency=0 消除 CPU C-State 唤醒抖动
sudo tee /etc/systemd/system/strata-dma-latency.service >/dev/null <<'EOF'
[Unit]
Description=Hold /dev/cpu_dma_latency=0 for low-jitter MoE CPU expert dispatch
After=multi-user.target

[Service]
Type=simple
ExecStart=/usr/bin/python3 -c "import os,struct,time; fd=os.open('/dev/cpu_dma_latency',os.O_WRONLY); os.write(fd,struct.pack('i',0)); time.sleep(10**9)"
Restart=always

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload && sudo systemctl enable --now strata-dma-latency.service
```

---

## 启动成功金标准日志

启动 `strata-ampere` 后，日志中出现以下关键信息即表示完整生效：

```text
strata generate: expert arena: cudaHostRegister PORTABLE ok; hugetlb 1 GB pages (72 x 1 GiB)
strata tp_comm: NVLink/P2P enabled (vmm-push, decode=p2p, CUDA0 <-> CUDA1)
strata verify: window up to 12 tokens, 42.3 MiB of device buffers [TP2 Vocab-Parallel lm_head]
strata dflash2: P2P TP=2 draft head ON (GPU0 53152 rows + GPU1 53147 rows, 73.0 MiB/GPU)
strata serve: STRATA_TP2=1 ready: CUDA0 (...) + CUDA1 (...) = ~10,000+ total resident experts
```

---

## 常见排坑速查（FAQ）

- **为什么配置里要把 `--spec 8 --draft-conf 0.50` 写进 `user_args`？**
  `serve/strata_control/drafting.py` 会将 `args` 中的 `--spec` 重置为默认值；放进 `user_args` 才能保留自定义步长。
- **从无 P2P 升级到 P2P（或切换 `--loop-passes`）后速度异常？**
  删除旧的 `draft-costs.json` 让引擎重新校准窗口延迟（`v1.9.1+` 已按 `|loopT=N` 自动区分 `T=1` 与 `T=2` 表项）。
- **已开启 32 GiB ReBAR 时出现 P2P 全零或 `remoteWMBoxLocalAddr` 报错？**
  在 `595.99.02` 驱动下，若已扩容至 `32 GiB` BAR1，请勿设置 `RMForceStaticBar1=0`（改用原生 Static BAR1 模式即可稳定 P2P）。
- **开源内核模块（GSP）+ `--kv-resident` 超长上下文流式搬运时出现无 AER 的 `Xid 79 (GPU has fallen off the bus)`？**
  在高并发 Copy Engine 双向 DMA（如 PCIe 3.0 / 32 GiB ReBAR / 615.x 开源驱动 + `dynbar1-p2p`）下，`kv_unstage_to_host` 的 D2H Copy Engine DMA 可能与 H2D/P2P 叠加触发 GSP-RM 掉卡。设置 **`STRATA_KV_HOST_DMA=0`**（改由 kernel 直接写入 mapped host RAM）即可彻底规避，实测 400K+ 上下文 0 Xid 且吞吐几乎无损（参见 Issue #6）。
- **`insmod nvidia.ko` 报 `Unknown symbol ecc_*`？**
  先执行 `sudo modprobe ecc ecdh_generic`。
- **`rmmod nvidia` 报 `Module nvidia is in use`？**
  执行 `sudo lsof /dev/nvidia*` 排查残留进程，并先停掉 `nvidia-persistenced` 与监控服务。
- **常用 A/B 环境变量开关（无需重编）**：
  - `STRATA_TP_AR_P2P=0`：关闭 P2P（对照组）
  - `STRATA_DF2_HEAD_Q4=0`：切回 DFlash2 F16 草稿头
  - `STRATA_DF2_PROB_SAMPLE=0`：关闭 DFlash2 图内概率拒收采样
  - `STRATA_LOOP_PROF_WEIGHT=0`：关闭 `v1.9.1` Looped `16..31` 层 `T` 加权专家重排
  - `STRATA_LOOP_FP16=1`：实验性 FP16 LoRA 权重（默认 `0`，严守原生 FP32 无损）
  - `STRATA_KV_HOST_DMA=0`：`--kv-resident` 场景关闭 prefill Copy Engine D2H DMA，规避开源驱动/GSP 超长上下文 `Xid 79` 掉总线
