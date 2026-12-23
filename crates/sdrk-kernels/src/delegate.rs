//! The `delegate!` macro.

/// Implements kernel traits for [`Sdrk`](crate::Sdrk) by delegation and builds the
/// backend table behind [`backend_for`](crate::backend_for) and
/// [`backend_table`](crate::backend_table) from the same entries.
///
/// Each entry has the form
/// `Trait<Type>::method(&self, arg: Ty, ...) -> Ret => Backend`, entries are separated
/// by `;`. A generic method lists its generics and bounds in square brackets after the
/// name: `Trait<Type>::method[A: Bound, B: Other](&self, ...) -> Ret => Backend`. `Backend` is a unit struct that implements the trait and
/// [`BackendName`](crate::BackendName). The macro must be invoked exactly once
/// (it also defines `backend_for` and `backend_table`); later backends only change the `=> Backend`
/// target of an entry, guarded by `#[cfg(...)]`.
///
/// Kernels whose trait has no sample-type parameter (`RealFft`) are implemented by hand and
/// listed after the entries as `@extra [("kernel", SampleTypeIdent, Backend), ...]`; they only
/// add rows to the `backend_for` table.
///
/// The trait, the sample type and the result type must be in scope at the call site.
#[macro_export]
macro_rules! delegate {
    (
        $(
            $(#[$meta:meta])*
            $tr:ident < $ty:ident > :: $m:ident $([ $($gen:tt)* ])? ( &self $(, $a:ident : $at:ty)* $(,)? ) -> $ret:ty => $be:ident
        );+ $(;)?
        $(@extra [ $( ( $ek:literal , $ety:ident , $ebe:ident ) ),* $(,)? ])?
    ) => {
        $(
            $(#[$meta])*
            impl $tr<$ty> for $crate::Sdrk {
                #[inline]
                fn $m $(< $($gen)* >)? (&self $(, $a: $at)*) -> $ret {
                    <$be as $tr<$ty>>::$m(&$be $(, $a)*)
                }
            }
        )+

        /// Name of the implementation the facade uses for `kernel` on sample type `ty`,
        /// or `"none"` for an unknown combination. Every accelerated kernel reports `"simd"`; the
        /// level comes from `sdrk_kernels_simd::level_name()`, not from this table.
        ///
        /// ```
        /// use sdrk_kernels::{backend_for, SampleType};
        /// assert_eq!(backend_for("deemphasis", SampleType::Q15), "scalar");
        /// assert_eq!(backend_for("nope", SampleType::C32), "none");
        /// ```
        pub fn backend_for(kernel: &'static str, ty: $crate::SampleType) -> &'static str {
            for &(k, t, b) in BACKEND_TABLE {
                if t == ty && k == kernel {
                    return b;
                }
            }
            "none"
        }

        /// Every kernel and sample type of the facade with the name of the implementation it
        /// uses (`"simd"`, `"scalar"` or `"chained"`), as [`backend_for`] reports it.
        ///
        /// ```
        /// use sdrk_kernels::{backend_for, backend_table};
        /// for &(kernel, ty, backend) in backend_table() {
        ///     assert_eq!(backend_for(kernel, ty), backend);
        /// }
        /// ```
        #[must_use]
        pub fn backend_table() -> &'static [(&'static str, $crate::SampleType, &'static str)] {
            BACKEND_TABLE
        }

        /// The rows behind [`backend_for`] and [`backend_table`].
        const BACKEND_TABLE: &[(&str, $crate::SampleType, &str)] = &[
            $(
                $(#[$meta])*
                (
                    ::core::stringify!($m),
                    <$ty as $crate::Sample>::TYPE,
                    <$be as $crate::BackendName>::NAME,
                ),
            )+
            $($(
                (
                    $ek,
                    <$ety as $crate::Sample>::TYPE,
                    <$ebe as $crate::BackendName>::NAME,
                ),
            )*)?
        ];
    };
}
