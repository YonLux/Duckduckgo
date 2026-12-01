## 课程设计快速说明

### 训练动作 shimmy （摇肩舞）
如下述视频：   在 "mycode\_shimmy_model4500_behind.mp4"  中。
<video width="600" controls>
  <source src="mycode\_shimmy_model4500_behind.mp4" type="video/mp4">

</video>

---
### 训练框架基于mjlab
![alt text](image.png)

---
### 实验改进
由于ppo架构和该项目已经趋于成熟我们将在AC层面上进行改进调整。提出了风险自适应的平滑策略网络。
详细见文档4.3节

---
### 主要的代码书写在以下文件夹
- /mycode
- /src/tasks/mdp.py
- /src/tasks/microduck_shimmy_env_cfg.py
![alt text](image-1.png)
![alt text](image-2.png)