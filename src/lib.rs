use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Const(f32),
    Ref(&'static str),
    Osc { id: usize, freq: f32 },
    Noise { id: usize },
    Add(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    Let { name: &'static str, expr: Expr },
    OutExpr { expr: Expr },
}

#[derive(Debug, Clone, Default)]
pub struct Patch {
    ops: Vec<Op>,
}

impl Patch {
    pub fn new(ops: Vec<Op>) -> Self {
        Self { ops }
    }

    pub fn ops(&self) -> &[Op] {
        &self.ops
    }

    pub fn render(&self, duration_seconds: f32, sample_rate: u32) -> Vec<f32> {
        let total_samples = (duration_seconds.max(0.0) * sample_rate as f32) as usize;
        let mut out = vec![0.0; total_samples];
        let mut phases: HashMap<usize, f32> = HashMap::new();
        let mut rng = Lcg::new(0xCAFE_BABE);

        for sample in &mut out {
            let mut values: HashMap<&'static str, f32> = HashMap::new();
            let mut frame_out = 0.0;

            for op in &self.ops {
                match op {
                    Op::Let { name, expr } => {
                        let v = eval_expr(expr, &values, &mut phases, &mut rng, sample_rate);
                        values.insert(name, v);
                    }
                    Op::OutExpr { expr } => {
                        frame_out = eval_expr(expr, &values, &mut phases, &mut rng, sample_rate);
                    }
                }
            }

            *sample = frame_out;
        }

        out
    }
}

fn eval_expr(
    expr: &Expr,
    values: &HashMap<&'static str, f32>,
    phases: &mut HashMap<usize, f32>,
    rng: &mut Lcg,
    sample_rate: u32,
) -> f32 {
    match expr {
        Expr::Const(v) => *v,
        Expr::Ref(name) => *values.get(name).unwrap_or(&0.0),
        Expr::Osc { id, freq } => {
            let phase = phases.entry(*id).or_insert(0.0);
            let current = (std::f32::consts::TAU * *phase).sin();
            *phase = (*phase + *freq / sample_rate as f32).fract();
            current
        }
        Expr::Noise { .. } => rng.next_f32(),
        Expr::Add(a, b) => {
            eval_expr(a, values, phases, rng, sample_rate)
                + eval_expr(b, values, phases, rng, sample_rate)
        }
        Expr::Mul(a, b) => {
            eval_expr(a, values, phases, rng, sample_rate)
                * eval_expr(b, values, phases, rng, sample_rate)
        }
    }
}

#[doc(hidden)]
pub fn fresh_expr_id() -> usize {
    static NEXT_ID: AtomicUsize = AtomicUsize::new(1);
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

#[macro_export]
macro_rules! pd_expr {
    (const($value:expr)) => {
        $crate::Expr::Const($value)
    };
    (ref($name:literal)) => {
        $crate::Expr::Ref($name)
    };
    (osc($freq:expr)) => {
        $crate::Expr::Osc {
            id: $crate::fresh_expr_id(),
            freq: $freq,
        }
    };
    (noise()) => {
        $crate::Expr::Noise {
            id: $crate::fresh_expr_id(),
        }
    };
    (add($a:ident ( $($a_args:tt)* ), $b:ident ( $($b_args:tt)* ))) => {
        $crate::Expr::Add(
            Box::new($crate::pd_expr!($a($($a_args)*))),
            Box::new($crate::pd_expr!($b($($b_args)*))),
        )
    };
    (mul($a:ident ( $($a_args:tt)* ), $b:ident ( $($b_args:tt)* ))) => {
        $crate::Expr::Mul(
            Box::new($crate::pd_expr!($a($($a_args)*))),
            Box::new($crate::pd_expr!($b($($b_args)*))),
        )
    };
}

#[macro_export]
macro_rules! pd_stmt {
    (const($name:literal, $value:expr)) => {
        $crate::Op::Let {
            name: $name,
            expr: $crate::Expr::Const($value),
        }
    };
    (osc($name:literal, $freq:expr)) => {
        $crate::Op::Let {
            name: $name,
            expr: $crate::Expr::Osc {
                id: $crate::fresh_expr_id(),
                freq: $freq,
            },
        }
    };
    (noise($name:literal)) => {
        $crate::Op::Let {
            name: $name,
            expr: $crate::Expr::Noise {
                id: $crate::fresh_expr_id(),
            },
        }
    };
    (add($name:literal, $a:literal, $b:literal)) => {
        $crate::Op::Let {
            name: $name,
            expr: $crate::Expr::Add(
                Box::new($crate::Expr::Ref($a)),
                Box::new($crate::Expr::Ref($b)),
            ),
        }
    };
    (mul($name:literal, $a:literal, $b:literal)) => {
        $crate::Op::Let {
            name: $name,
            expr: $crate::Expr::Mul(
                Box::new($crate::Expr::Ref($a)),
                Box::new($crate::Expr::Ref($b)),
            ),
        }
    };
    (let($name:literal, $expr_name:ident ( $($expr_args:tt)* ))) => {
        $crate::Op::Let {
            name: $name,
            expr: $crate::pd_expr!($expr_name($($expr_args)*)),
        }
    };
    (out($src:literal)) => {
        $crate::Op::OutExpr {
            expr: $crate::Expr::Ref($src),
        }
    };
    (out($expr_name:ident ( $($expr_args:tt)* ))) => {
        $crate::Op::OutExpr {
            expr: $crate::pd_expr!($expr_name($($expr_args)*)),
        }
    };
}

#[macro_export]
macro_rules! pd_patch {
    ($( $name:ident ( $($args:tt)* ) ; )* ) => {
        $crate::Patch::new(vec![
            $( $crate::pd_stmt!($name($($args)*)) ),*
        ])
    };
}

#[derive(Debug, Clone)]
struct Lcg {
    state: u64,
}

impl Lcg {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u32(&mut self) -> u32 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.state >> 32) as u32
    }

    fn next_f32(&mut self) -> f32 {
        let v = self.next_u32() as f32 / u32::MAX as f32;
        v * 2.0 - 1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_patch_with_pd_style_macro() {
        let patch = pd_patch! {
            osc("carrier", 440.0);
            osc("lfo", 2.0);
            mul("am", "carrier", "lfo");
            out("am");
        };

        assert_eq!(patch.ops().len(), 4);
        assert!(matches!(
            patch.ops()[0],
            Op::Let {
                name: "carrier",
                ..
            }
        ));
        assert!(matches!(patch.ops()[3], Op::OutExpr { .. }));
    }

    #[test]
    fn supports_nested_expression_calls() {
        let patch = pd_patch! {
            const("one", 1.0);
            out(add(ref("one"), mul(const(0.5), const(0.5))));
        };

        let samples = patch.render(0.01, 48_000);
        assert!(!samples.is_empty());
        assert!(samples.iter().all(|s| (*s - 1.25).abs() < f32::EPSILON));
    }

    #[test]
    fn renders_expected_number_of_samples() {
        let patch = pd_patch! {
            out(const(1.0));
        };

        let samples = patch.render(0.25, 48_000);
        assert_eq!(samples.len(), 12_000);
        assert!(samples.iter().all(|s| (*s - 1.0).abs() < f32::EPSILON));
    }
}
