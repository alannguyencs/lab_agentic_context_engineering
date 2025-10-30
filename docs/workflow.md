# ACE Nutrition Analysis Workflow

## System Architecture

```mermaid
graph TB
    subgraph "Data Layer"
        IMG[Dish Image<br/>JPG/PNG]
        GT[Ground Truth<br/>calories, fat, carb, protein]
        PB[(Context Playbook<br/>strategies, visual_cues,<br/>common_patterns,<br/>failure_cases,<br/>calibration_insights)]
    end
    
    subgraph "ACE Components"
        GEN[Generator<br/>Gemini Vision API]
        REF[Reflector<br/>Error Analysis]
        CUR[Curator<br/>Playbook Evolution]
    end
    
    subgraph "Output"
        PRED[Nutrition Prediction<br/>calories, fat, carb, protein]
        TRAJ[Trajectory Record<br/>prediction + metrics]
        INSIGHT[Reflector Insight<br/>error patterns + recommendations]
        PB_NEW[Updated Playbook<br/>new bullets + refinement]
    end
    
    IMG --> GEN
    PB --> GEN
    GEN --> PRED
    
    PRED --> TRAJ
    GT --> TRAJ
    
    TRAJ --> REF
    IMG --> REF
    REF --> INSIGHT
    
    INSIGHT --> CUR
    PB --> CUR
    CUR --> PB_NEW
    PB_NEW --> PB
    
    style GEN fill:#4CAF50
    style REF fill:#2196F3
    style CUR fill:#FF9800
    style PB fill:#9C27B0
```
