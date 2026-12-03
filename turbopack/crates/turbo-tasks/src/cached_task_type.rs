//! [`CachedTaskType`]: the identity of a cached task, its function, `this` and argument, stored in
//! a single allocation behind the thin [`CachedTaskTypeArc`] pointer.
//!
//! Every persistent task keeps its task type alive (in its storage and the task cache), and every
//! task cache lookup hashes and compares task types, so their layout is hot. Instead of an `Arc`
//! pointing at a struct that points at a separately boxed argument, the argument is stored inline
//! after a fixed-size [`Header`]:
//!
//! ```text
//! CachedTaskTypeArc ──► [ count | arg metadata | native_fn | this | arg ... ]
//!                         └──────────── Header ────────────┘
//! ```
//!
//! The pointer stays one word (task storage and the task cache hold millions of them), and the
//! vtable of the argument, needed to use it as a `dyn DynTaskInputs`, is kept in the header.
//!
//! A task type is only ever created from a typed argument ([`CachedTaskTypeArc::new`]): call
//! sites keep the argument on the stack until a cache miss moves it into the allocation, and
//! decoding (see [`ArgMeta`](crate::macro_helpers::ArgMeta)) decodes it straight into a new task
//! type. There is deliberately no constructor from a `Box<dyn DynTaskInputs>`, which would cost an
//! extra allocation and copy.

use std::{
    fmt::{self, Debug, Display},
    hash::{BuildHasher, Hash},
    marker::PhantomData,
    ops::Deref,
    ptr::{self, DynMetadata, NonNull},
    sync::atomic::{self, AtomicUsize, Ordering},
};

use bincode::{
    Decode, Encode,
    error::{DecodeError, EncodeError},
};
use turbo_bincode::{
    TurboBincodeDecode, TurboBincodeDecoder, TurboBincodeEncode, TurboBincodeEncoder,
    impl_decode_for_turbo_bincode_decode, impl_encode_for_turbo_bincode_encode, new_hash_encoder,
};
use turbo_tasks_hash::DeterministicHasher;

use crate::{RawVc, dyn_task_inputs::DynTaskInputs, macro_helpers::NativeFunction, registry};

/// The fixed-size prefix of every [`CachedTaskType`] allocation.
#[repr(C)]
struct Header {
    /// Reference count of the [`CachedTaskTypeArc`]s pointing at this allocation.
    count: AtomicUsize,
    /// Metadata (vtable) of the argument as a `dyn DynTaskInputs`, which lets the thin
    /// [`CachedTaskTypeArc`] rebuild a reference to the whole, dynamically sized value.
    arg_metadata: DynMetadata<dyn DynTaskInputs>,
    native_fn: &'static NativeFunction,
    this: Option<RawVc>,
}

/// A normal task execution containing a native (rust) function. This type is passed into the
/// backend either to execute a function or to look up a cached result.
///
/// Only exists inside a [`CachedTaskTypeArc`] allocation (the fields are private), so it is always
/// used as `&CachedTaskType`, a reference that covers the argument too.
///
/// `#[repr(C)]` makes the layout of `CachedTaskType<T>` (allocated with the argument's concrete
/// type) the same as the one the compiler computes for the unsized `CachedTaskType<dyn ..>` from
/// the argument's vtable: the [`Header`] at offset 0, then the argument at the header's size
/// rounded up to the argument's alignment.
#[repr(C)]
pub struct CachedTaskType<A: ?Sized = dyn DynTaskInputs> {
    header: Header,
    arg: A,
}

impl CachedTaskType {
    /// The function this task executes.
    #[inline]
    pub fn native_fn(&self) -> &'static NativeFunction {
        self.header.native_fn
    }

    /// The `self` value of a method call, if any.
    #[inline]
    pub fn this(&self) -> Option<RawVc> {
        self.header.this
    }

    /// The (resolved) arguments of the call.
    #[inline]
    pub fn arg(&self) -> &dyn DynTaskInputs {
        &self.arg
    }

    /// Get the name of the function. Equivalent to the
    /// [`Display`]/[`ToString::to_string`] implementation, but does not allocate a [`String`].
    pub fn get_name(&self) -> &'static str {
        self.native_fn().ty.name
    }

    /// Encodes this task type directly to a hasher, avoiding buffer allocation.
    ///
    /// This uses the same encoding logic as [`TurboBincodeEncode`] but writes
    /// directly to a [`DeterministicHasher`] instead of a buffer.
    pub fn hash_encode<H: DeterministicHasher>(&self, hasher: &mut H) {
        Self::hash_encode_components(self.native_fn(), self.this(), self.arg(), hasher);
    }

    /// Compute the hash of a task type from its individual components, matching the Hash impl.
    /// This avoids constructing a full CachedTaskType just to compute the hash.
    pub fn hash_from_components(
        hasher: &impl BuildHasher,
        native_fn: &'static NativeFunction,
        this: Option<RawVc>,
        arg: &dyn DynTaskInputs,
    ) -> u64 {
        use std::hash::Hasher;
        let mut state = hasher.build_hasher();
        native_fn.hash(&mut state);
        this.hash(&mut state);
        arg.hash(&mut state);
        state.finish()
    }

    /// Compute the deterministic hash for backing storage from components.
    ///
    /// This mirrors the logic in [`CachedTaskType::hash_encode`] but works with
    /// borrowed components, avoiding the need to construct a full [`CachedTaskType`].
    pub fn hash_encode_components<H: DeterministicHasher>(
        native_fn: &'static NativeFunction,
        this: Option<RawVc>,
        arg: &dyn DynTaskInputs,
        hasher: &mut H,
    ) {
        let fn_id = registry::get_function_id(native_fn);
        {
            let mut encoder = new_hash_encoder(hasher);
            Encode::encode(&fn_id, &mut encoder).expect("fn_id encoding should not fail");
            Encode::encode(&this, &mut encoder).expect("this encoding should not fail");
        }
        (native_fn.arg_meta.hash_encode)(arg, hasher);
    }

    /// Check equality of components against this CachedTaskType.
    pub fn eq_components(
        &self,
        native_fn: &'static NativeFunction,
        this: Option<RawVc>,
        arg: &dyn DynTaskInputs,
    ) -> bool {
        ptr::eq(self.native_fn(), native_fn) && self.this() == this && *self.arg() == *arg
    }
}

impl PartialEq for CachedTaskType {
    fn eq(&self, other: &Self) -> bool {
        self.eq_components(other.native_fn(), other.this(), other.arg())
    }
}

impl Eq for CachedTaskType {}

impl Hash for CachedTaskType {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.native_fn().hash(state);
        self.this().hash(state);
        self.arg().hash(state);
    }
}

impl Debug for CachedTaskType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CachedTaskType")
            .field("native_fn", &self.native_fn())
            .field("this", &self.this())
            .field("arg", &self.arg())
            .finish()
    }
}

impl Display for CachedTaskType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.get_name())
    }
}

/// A reference-counted, one-word pointer to a [`CachedTaskType`], which it owns together with its
/// argument in a single allocation (see the module docs).
///
/// Like `triomphe::Arc` it has no weak count. Equality and hashing are by value, so it can key
/// the task cache.
pub struct CachedTaskTypeArc {
    ptr: NonNull<Header>,
    _owns: PhantomData<CachedTaskType>,
}

// SAFETY: the pointee is only accessed through shared references and an atomic reference count,
// and its argument is `Send + Sync` (a `DynTaskInputs` bound).
unsafe impl Send for CachedTaskTypeArc {}
// SAFETY: see above.
unsafe impl Sync for CachedTaskTypeArc {}

impl CachedTaskTypeArc {
    /// Allocates a task type holding `arg`, which must be the argument type `native_fn` expects
    /// (its [`ArgMeta`](crate::macro_helpers::ArgMeta) encodes it by downcasting).
    pub fn new<T: DynTaskInputs>(
        native_fn: &'static NativeFunction,
        this: Option<RawVc>,
        arg: T,
    ) -> Self {
        let arg_metadata = ptr::metadata(ptr::null::<T>() as *const dyn DynTaskInputs);
        let value = Box::new(CachedTaskType {
            header: Header {
                count: AtomicUsize::new(1),
                arg_metadata,
                native_fn,
                this,
            },
            arg,
        });
        // The header is the first field of the `#[repr(C)]` `CachedTaskType<T>`.
        Self {
            ptr: NonNull::from(Box::leak(value)).cast::<Header>(),
            _owns: PhantomData,
        }
    }

    fn header(&self) -> &Header {
        // SAFETY: the allocation stays alive while `self` holds a reference, and starts with a
        // `Header`.
        unsafe { self.ptr.as_ref() }
    }

    /// A pointer to the whole, dynamically sized `CachedTaskType`, with the provenance of the
    /// allocation.
    fn as_ptr(&self) -> *mut CachedTaskType {
        ptr::from_raw_parts_mut(self.ptr.as_ptr(), self.header().arg_metadata)
    }

    pub fn count(&self) -> usize {
        self.header().count.load(Ordering::Relaxed)
    }

    pub fn ptr_eq(a: &Self, b: &Self) -> bool {
        a.ptr == b.ptr
    }
}

impl Clone for CachedTaskTypeArc {
    fn clone(&self) -> Self {
        // Relaxed is enough, like `Arc::clone`: a new reference can only be created from an
        // existing one, which keeps the allocation alive.
        let old = self.header().count.fetch_add(1, Ordering::Relaxed);
        if old > isize::MAX as usize {
            std::process::abort();
        }
        Self {
            ptr: self.ptr,
            _owns: PhantomData,
        }
    }
}

impl Drop for CachedTaskTypeArc {
    fn drop(&mut self) {
        // Release/Acquire like `Arc::drop`, so every use of the value happens before it is freed.
        if self.header().count.fetch_sub(1, Ordering::Release) != 1 {
            return;
        }
        atomic::fence(Ordering::Acquire);
        // SAFETY: this was the last reference. The allocation was made by `Box` for a
        // `CachedTaskType<T>`, which has the layout of the unsized `CachedTaskType` described by
        // the stored metadata, so `Box` can drop the argument through its vtable and free it.
        drop(unsafe { Box::from_raw(self.as_ptr()) });
    }
}

impl Deref for CachedTaskTypeArc {
    type Target = CachedTaskType;

    #[inline]
    fn deref(&self) -> &CachedTaskType {
        // SAFETY: the allocation is alive while `self` exists and is only mutated through the
        // atomic count.
        unsafe { &*self.as_ptr() }
    }
}

impl AsRef<CachedTaskType> for CachedTaskTypeArc {
    fn as_ref(&self) -> &CachedTaskType {
        self
    }
}

impl std::borrow::Borrow<CachedTaskType> for CachedTaskTypeArc {
    #[inline]
    fn borrow(&self) -> &CachedTaskType {
        self
    }
}

impl PartialEq for CachedTaskTypeArc {
    fn eq(&self, other: &Self) -> bool {
        Self::ptr_eq(self, other) || **self == **other
    }
}

impl Eq for CachedTaskTypeArc {}

impl Hash for CachedTaskTypeArc {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        (**self).hash(state);
    }
}

impl Debug for CachedTaskTypeArc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Debug::fmt(&**self, f)
    }
}

impl Display for CachedTaskTypeArc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Display::fmt(&**self, f)
    }
}

impl TurboBincodeEncode for CachedTaskTypeArc {
    fn encode(&self, encoder: &mut TurboBincodeEncoder) -> Result<(), EncodeError> {
        let native_fn = self.native_fn();
        Encode::encode(&registry::get_function_id(native_fn), encoder)?;
        Encode::encode(&self.this(), encoder)?;
        (native_fn.arg_meta.bincode.0)(self.arg(), encoder)?;
        Ok(())
    }
}

impl<Context> TurboBincodeDecode<Context> for CachedTaskTypeArc {
    fn decode(decoder: &mut TurboBincodeDecoder) -> Result<Self, DecodeError> {
        let native_fn = registry::get_native_function(Decode::decode(decoder)?);
        let this = Decode::decode(decoder)?;
        // Decodes the argument with its concrete type and moves it into the new task type.
        (native_fn.arg_meta.bincode.1)(decoder, native_fn, this)
    }
}

impl_encode_for_turbo_bincode_encode!(CachedTaskTypeArc);
impl_decode_for_turbo_bincode_decode!(CachedTaskTypeArc);
bincode::impl_borrow_decode!(CachedTaskTypeArc);

#[cfg(test)]
mod tests {
    use std::{
        collections::hash_map::RandomState,
        hash::BuildHasher,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use bincode::Encode;
    use turbo_bincode::{
        new_turbo_bincode_decoder, new_turbo_bincode_encoder, turbo_bincode_decode,
        turbo_bincode_encode,
    };
    use turbo_tasks_hash::Xxh3Hash64Hasher;

    use super::{CachedTaskType, CachedTaskTypeArc};
    use crate::{
        RawVc, TaskId,
        dyn_task_inputs::DynTaskInputs,
        macro_helpers::{ArgMeta, NativeFunction, into_task_fn},
        registry,
    };

    fn dummy_fn() {}

    // Most argument types below differ from the declared `ArgMeta`, which is only used to encode,
    // decode and hash-encode arguments. The tests that do that use the declared `(i32, String)`.
    static FN: NativeFunction = NativeFunction::new(
        "dummy_fn",
        "dummy_fn",
        ArgMeta::new::<(i32, String)>(),
        &into_task_fn(dummy_fn),
        false,
        false,
    );

    fn registered_fn() {}

    // Encoding a whole task type needs a registry id for its function.
    crate::register_function!(
        REGISTERED_FN = NativeFunction::new(
            "registered_fn",
            "turbo-tasks::cached_task_type::tests::registered_fn",
            ArgMeta::new::<(i32, String)>(),
            &into_task_fn(registered_fn),
            false,
            false,
        )
    );

    fn this() -> Option<RawVc> {
        Some(RawVc::task_output(TaskId::new(1).unwrap()))
    }

    fn deterministic_hash(task: &CachedTaskType) -> u64 {
        let mut hasher = Xxh3Hash64Hasher::new();
        task.hash_encode(&mut hasher);
        hasher.finish()
    }

    #[test]
    fn arc_is_one_word() {
        assert_eq!(size_of::<CachedTaskTypeArc>(), size_of::<usize>());
        assert_eq!(size_of::<Option<CachedTaskTypeArc>>(), size_of::<usize>());
    }

    #[test]
    fn accessors_and_equality() {
        let a = CachedTaskTypeArc::new(&FN, this(), (7i32, String::from("seven")));
        let b = CachedTaskTypeArc::new(&FN, this(), (7i32, String::from("seven")));
        assert_eq!(a, b);
        assert!(!CachedTaskTypeArc::ptr_eq(&a, &b));
        let rs = RandomState::new();
        assert_eq!(rs.hash_one(&a), rs.hash_one(&b));
        assert!(std::ptr::eq(a.native_fn(), &FN));
        assert_eq!(a.this(), this());
        assert!(a.eq_components(&FN, this(), &(7i32, String::from("seven"))));
        assert!(!a.eq_components(&FN, None, &(7i32, String::from("seven"))));
        assert!(!a.eq_components(&FN, this(), &(8i32, String::from("seven"))));
        assert_ne!(
            a,
            CachedTaskTypeArc::new(&FN, None, (7i32, String::from("seven")))
        );
    }

    #[test]
    fn decodes_into_the_allocation() {
        let arg = (7i32, String::from("seven"));
        let mut buffer = Vec::new();
        arg.encode(&mut new_turbo_bincode_encoder(&mut buffer))
            .unwrap();
        let decoded =
            (FN.arg_meta.bincode.1)(&mut new_turbo_bincode_decoder(&buffer), &FN, this()).unwrap();
        assert_eq!(decoded, CachedTaskTypeArc::new(&FN, this(), arg.clone()));
        assert_eq!(decoded.count(), 1);

        // Re-encoding the decoded argument gives the same bytes.
        let mut reencoded = Vec::new();
        (FN.arg_meta.bincode.0)(
            decoded.arg(),
            &mut new_turbo_bincode_encoder(&mut reencoded),
        )
        .unwrap();
        assert_eq!(reencoded, buffer);
    }

    #[test]
    fn decoding_a_truncated_argument_fails() {
        let arg = (7i32, String::from("seven"));
        let mut buffer = Vec::new();
        arg.encode(&mut new_turbo_bincode_encoder(&mut buffer))
            .unwrap();
        buffer.pop();
        assert!(
            (FN.arg_meta.bincode.1)(&mut new_turbo_bincode_decoder(&buffer), &FN, this()).is_err()
        );
    }

    // The registry is gathered from linker sections, which Miri doesn't support.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn persisted_format_and_hash_are_unchanged() {
        let arg = (7i32, String::from("seven"));
        let task = CachedTaskTypeArc::new(&REGISTERED_FN, this(), arg.clone());

        // The format the task type had before it was stored in a single allocation.
        let mut expected = Vec::new();
        {
            let mut encoder = new_turbo_bincode_encoder(&mut expected);
            registry::get_function_id(&REGISTERED_FN)
                .encode(&mut encoder)
                .unwrap();
            this().encode(&mut encoder).unwrap();
            arg.encode(&mut encoder).unwrap();
        }
        let encoded = turbo_bincode_encode(&task).unwrap();
        assert_eq!(encoded, expected);

        let decoded: CachedTaskTypeArc = turbo_bincode_decode(&encoded).unwrap();
        assert_eq!(decoded, task);
        assert!(std::ptr::eq(decoded.native_fn(), &REGISTERED_FN));
        assert_eq!(decoded.count(), 1);
        assert_eq!(turbo_bincode_encode(&decoded).unwrap(), expected);

        let hash = deterministic_hash(&task);
        assert_eq!(deterministic_hash(&decoded), hash);
        let mut hasher = Xxh3Hash64Hasher::new();
        CachedTaskType::hash_encode_components(&REGISTERED_FN, this(), &arg, &mut hasher);
        assert_eq!(hasher.finish(), hash);
    }

    #[test]
    fn zero_sized_arguments() {
        let task = CachedTaskTypeArc::new(&FN, None, ());
        assert_eq!(task, CachedTaskTypeArc::new(&FN, None, ()));
        assert_eq!(size_of_val(task.arg()), 0);
    }

    #[derive(Debug, PartialEq, Eq, Hash)]
    #[repr(align(64))]
    struct OverAligned([u8; 64]);

    #[derive(Debug, PartialEq, Eq, Hash)]
    #[repr(align(64))]
    struct OverAlignedZst;

    #[test]
    fn over_aligned_arguments() {
        let task = CachedTaskTypeArc::new(&FN, this(), OverAligned([3; 64]));
        let arg: *const dyn DynTaskInputs = task.arg();
        assert_eq!(arg.cast::<u8>().addr() % 64, 0);
        assert!(task.eq_components(&FN, this(), &OverAligned([3; 64])));

        let task = CachedTaskTypeArc::new(&FN, this(), OverAlignedZst);
        let arg: *const dyn DynTaskInputs = task.arg();
        assert_eq!(size_of_val(task.arg()), 0);
        assert_eq!(arg.cast::<u8>().addr() % 64, 0);
        assert!(task.eq_components(&FN, this(), &OverAlignedZst));
    }

    static DROPS: AtomicUsize = AtomicUsize::new(0);

    #[derive(Debug, PartialEq, Eq, Hash)]
    struct CountsDrops(Vec<u32>);

    impl Drop for CountsDrops {
        fn drop(&mut self) {
            DROPS.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn drops_the_argument_once_after_the_last_reference() {
        DROPS.store(0, Ordering::SeqCst);
        let task = CachedTaskTypeArc::new(&FN, None, CountsDrops(vec![1, 2, 3]));
        let clone = task.clone();
        assert_eq!(task.count(), 2);
        drop(task);
        assert_eq!(clone.count(), 1);
        assert_eq!(DROPS.load(Ordering::SeqCst), 0);
        drop(clone);
        assert_eq!(DROPS.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn clones_across_threads() {
        let task = CachedTaskTypeArc::new(&FN, this(), (1u64, String::from("x")));
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let task = task.clone();
                scope.spawn(move || {
                    for _ in 0..10 {
                        let clone = task.clone();
                        assert!(clone.eq_components(&FN, this(), &(1u64, String::from("x"))));
                    }
                });
            }
        });
        assert_eq!(task.count(), 1);
    }
}
