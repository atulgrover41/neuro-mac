use criterion::{black_box, criterion_group, criterion_main, Criterion};
use neuro_core::reservoir::Reservoir;
use candle_core::{Device, Tensor};

fn criterion_benchmark(c: &mut Criterion) {
    let device = Device::new_metal(0).unwrap_or(Device::Cpu);
    let mut brain = Reservoir::new(10, 500, 0.1, 0.9, &device).unwrap();
    let input = Tensor::randn(0.0f32, 1.0, (10, 1), &device).unwrap();
    
    c.bench_function("reservoir_forward", |b| b.iter(|| {
        brain.forward(black_box(&input)).unwrap()
    }));
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
