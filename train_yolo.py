from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('yolo11n.pt')

    # 2. 开始训练
    model.train(
        # === 基础配置 ===
        data='xray_data.yaml',  # 你的配置文件路径
        project='runs/xray',  # 项目文件夹
        name='xray_yolo11n',  # 任务名
        device=0,  # 显卡

    
        epochs=200,  # 
        #patience=50,  # 
        cos_lr=True,  # 
        warmup_epochs=5,  #

        # === 核心策略：针对 X 光片 (灰度/微小瑕疵) 的优化 ===
        imgsz=640,  # 

        batch=16,  # 如果 imgsz=640，这里可以开 16 或 32。

        # === 数据增强微调 (去除非必要增强) ===
        # X光片是灰白的，颜色增强对它没用，反而会干扰模型
        hsv_h=0.0,  # 色调变动关掉 (X光没颜色)
        hsv_s=0.0,  # 饱和度变动关掉
        hsv_v=0.4,  # 亮度变动保留 (X光片会有明暗差异)

       # flipud=0.5,  # 上下翻转。X光片通常可以倒着看，开启这个能增加数据多样性
        fliplr=0.5,  # 左右翻转。

        close_mosaic=20,  # 【关键】最后 20 轮关闭 Mosaic 增强。

        # === 硬件加速 ===
        workers=4,
        cache=True,  # 把图片读进内存，训练飞快
        amp=True,  # 混合精度
        verbose=True
    )
