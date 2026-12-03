# PPSSPP

本项目针对 PPSSPP 源码提交 `0028f30da6784570264a41ef6cce1c3963692ea7`。先按 [上游 Linux 构建说明](https://github.com/hrydgard/ppsspp/wiki/Build-instructions) 安装编译依赖。使用带子模块的源码树，在源码根目录依次执行：

```bash
git checkout 0028f30da6784570264a41ef6cce1c3963692ea7
git submodule update --init --recursive
git apply /path/to/IndexAI/emulator/debugger-read-batch.patch
git apply /path/to/IndexAI/emulator/fedora-sdl.patch
git apply /path/to/IndexAI/emulator/headless-adhoc.patch
cmake -S . -B build -G Ninja -DHEADLESS=ON -DUSE_SYSTEM_FFMPEG=OFF
cmake --build build --target PPSSPPHeadless PPSSPPSDL
```

保留编译产物配套的 assets 与动态库。补丁涉及本机调试连接及无头 Ad Hoc 实例编号。评测结果中的 engine_sha256 对应实测二进制，重新编译可能得到不同哈希。上游各文件的许可和第三方声明继续适用。
