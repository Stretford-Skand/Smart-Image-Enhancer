```mermaid
flowchart TD
    User([User Request]) --> Coord

    subgraph Coord["COORDINATOR AGENT"]
        direction TB
        CT1["delegate_to_dataset_checker"]
        CT2["delegate_to_model_evaluator"]
    end

    Coord -->|tool_use| ET["execute_tool — Python router"]

    ET -->|spawns fresh loop| SA
    ET -->|spawns fresh loop| SB

    subgraph SA["SUBAGENT A — Dataset Checker"]
        direction TB
        SA1["check_file_exists"]
        SA2["get_image_info"]
    end

    subgraph SB["SUBAGENT B — Model Evaluator"]
        direction TB
        SB1["evaluate_psnr"]
        SB2["evaluate_ssim"]
    end

    SA -->|tool_result: validation report| Coord
    SB -->|tool_result: quality verdict| Coord

    Coord -->|end_turn| Report([Final Report])
```
