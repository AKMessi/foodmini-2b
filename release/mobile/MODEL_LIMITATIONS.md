# FoodMini Model Limitations

- FoodMini estimates visible component names and approximate masses from one image. It cannot infer
  depth, plate scale, occluded food, or exact density reliably.
- Portion mass is approximate. Small components produce especially high relative error, even when
  aggregate matched-component MAE passes the prototype gate.
- Component recall is limited. A user must be able to add, remove, rename, and reweigh items.
- The model must not calculate calories, macros, fibre, or other nutrition. Perform database lookup
  and arithmetic deterministically outside the model.
- Do not treat hidden ingredients, sauces, oils, or preparation methods as observed facts.
- The 100-image evaluation is a legally screened project subset, not a comprehensive cuisine,
  device, lighting, accessibility, demographic, or safety benchmark.
- No Indian-food specialization claim is made. No Food-R1 distillation claim is made: zero teacher
  samples entered v0.1 training.
- Desktop CUDA latency and memory do not predict iPhone or Android performance.
- This is a user-corrected prototype, not nutrition ground truth, medical advice, or an autonomous
  dietary system.
