## GDN gated refresh (b=0.8 when plain top-1 prob < 0.4; picked on dev half, scoring), test half

| bucket | n | gated vs plain ES | first-id | gated − fixed-b refresh first-id | gated − CAD first-id | gated − combo first-id | gated − CAD ES |
|---|---|---|---|---|---|---|---|
| ctx | 203 | +6.7 [+4.2,+9.2] | +12.8 [+7.9,+17.7] | +11.3 [+6.4,+16.3] | +5.9 [+1.5,+10.3] | +3.4 [-1.0,+7.9] | +4.3 [+2.2,+6.7] |
| infile | 111 | -0.3 [-2.9,+2.5] | -1.8 [-7.2,+3.6] | -3.6 [-9.0,+1.8] | +0.0 [-4.5,+5.4] | -0.9 [-6.3,+4.5] | -0.7 [-3.3,+1.8] |
| absent | 615 | -0.5 [-1.6,+0.7] | -0.5 [-1.3,+0.3] | -0.5 [-1.3,+0.2] | -0.5 [-1.3,+0.2] | -0.5 [-1.1,+0.2] | -0.6 [-1.7,+0.5] |
| all | 929 | +1.1 [+0.2,+2.1] | +2.3 [+0.9,+3.8] | +1.7 [+0.3,+3.1] | +1.0 [-0.2,+2.3] | +0.3 [-1.0,+1.6] | +0.5 [-0.5,+1.4] |

## CrossCodeEval generation vs Transformer (pooled two-fold, ctx-only n=363 unless noted)

- T + CAD (name-only; a=0.5 on test half, 0.25 on dev half) vs plain T, ctx (n=363): ES +1.3 [-0.1,+2.7], first-id +4.4 [+1.4,+7.4]
- T + CAD (name-only; a=0.5 on test half, 0.25 on dev half) vs plain T, infile (n=204): ES +0.2 [-1.5,+1.8], first-id -1.5 [-4.4,+1.5]
- T + CAD (name-only; a=0.5 on test half, 0.25 on dev half) vs plain T, absent (n=1290): ES -0.8 [-1.3,-0.4], first-id -0.5 [-1.0,-0.2]
- T + CAD (name-only; a=0.5 on test half, 0.25 on dev half) vs plain T, all (n=1857): ES -0.3 [-0.7,+0.2], first-id +0.3 [-0.4,+1.1]
- plain T first-id level (ctx): 43.0; T + CAD: 47.4
- gdn: plain 20.4, combo 35.0; combo − plain T -8.0 [-12.9,-3.0]; combo − (T+CAD) -12.4 [-17.1,-7.4]; ES combo − (T+CAD) -6.7 [-9.3,-4.4]
- gla: plain 9.9, combo 21.8; combo − plain T -21.2 [-27.0,-16.0]; combo − (T+CAD) -25.6 [-30.9,-20.4]; ES combo − (T+CAD) -12.3 [-14.9,-9.8]
- deltanet: plain 21.5, combo 37.5; combo − plain T -5.5 [-10.7,-0.3]; combo − (T+CAD) -9.9 [-14.9,-5.0]; ES combo − (T+CAD) -6.3 [-8.6,-3.7]
