# pairwise-audio-gapless-queue

## 领域

应用开发

## 主题

无损切歌与音频时钟校准

## 说明

切歌按缓冲就绪、预载按队列版本刷新、进度按音频时钟校准。

## 目录

- `cross/__init__.py`
- `cross/gapless.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_gapless.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
