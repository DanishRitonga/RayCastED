# RayCastED Architecture Diagram (Inference)

```mermaid
flowchart TD
    subgraph Input
        I["256×256 RGB Histopathology Tile"]
    end

    subgraph Backbone["ResoConv Backbone (YOLO26s)"]
        I --> B0["ResoConv<br/>DWT(haar, 2×2) → SE → Conv(1×1)<br/>64ch, 128×128"]
        B0 --> B1["ResoConv<br/>128ch, 64×64"]
        B1 --> B2["C3k2<br/>256ch, 64×64 (P2)"]
        B2 --> B3["ResoConv<br/>256ch, 32×32"]
        B3 --> B4["C3k2<br/>512ch, 32×32 (P3)"]
        B4 --> B5["ResoConv<br/>512ch, 16×16"]
        B5 --> B6["C3k2<br/>512ch, 16×16"]
        B6 --> B7["SPPF<br/>512ch, 16×16"]
        B7 --> B8["C2PSA<br/>512ch, 16×16 (P4)"]
    end

    subgraph Neck["FPN/PAN Neck"]
        B8 --> N0["Upsample"]
        B4 --> N0
        N0 --> N1["C3k2<br/>256ch, 32×32 (P3 FPN)"]
        N1 --> N2["Upsample"]
        B2 --> N2
        N2 --> N3["C3k2<br/>128ch, 64×64 (P2 FPN)"]
        N3 --> N4["ResoConv<br/>128ch, 32×32"]
        N1 --> N4
        N4 --> N5["C3k2<br/>256ch, 32×32 (P3 PAN)"]
        N5 --> N6["ResoConv<br/>256ch, 16×16"]
        B8 --> N6
        N6 --> N7["C3k2<br/>512ch, 16×16 (P4 PAN)"]
    end

    subgraph Head["Detection Head (o2o, NMS-free)"]
        N3 --> P2["P2 (stride 4, 128ch)"]
        N5 --> P3["P3 (stride 8, 256ch)"]
        N7 --> P4["P4 (stride 16, 512ch)"]

        subgraph PerScale["Per-Scale Head (×3)"]
            direction LR
            REG["Conv(3×3)→Conv(3×3)→RayRefine(dw3×3)→Conv2d(1×1)<br/>Regression: 66ch"]
            BIN["DWConv(3×3)→Conv(1×1)→DWConv(3×3)→Conv(1×1)→Conv2d(1×1)<br/>Binary: 1ch fg/bg"]
            CLS["DWConv(3×3)→Conv(1×1)→DWConv(3×3)→Conv(1×1)→Conv2d(1×1)<br/>Class: 5ch nuclei type"]
        end

        P2 --> REG
        P2 --> BIN
        P2 --> CLS
        P3 --> REG
        P3 --> BIN
        P3 --> CLS
        P4 --> REG
        P4 --> BIN
        P4 --> CLS
    end

    subgraph Inference["Inference Pipeline"]
        REG --> DECODE["Decode<br/>σ(xy)×2-0.5+anchor×stride<br/>softplus(rays)×imgsz"]
        BIN --> COMBINE["σ(binary) × σ(class)<br/>hard gate @ 0.01"]
        CLS --> COMBINE
        COMBINE --> ISC["Inter-Scale Competition<br/>softmax across P2/P3/P4"]
        DECODE --> OUT["Concatenate<br/>[dbox, scores]"]
        ISC --> OUT
        OUT --> TOPK["top-100 by confidence"]
        TOPK --> RESULT["Output: [N, 68]<br/>cx,cy,d₀..d₆₃,conf,cls"]
    end

    style Input fill:#e1f5fe
    style Backbone fill:#fff3e0
    style Neck fill:#e8f5e9
    style Head fill:#fce4ec
    style Inference fill:#f3e5f5
```
