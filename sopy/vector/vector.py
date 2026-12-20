####################  ##########################
################  SoPy        ##################
####################  ########################## 

################################################
###          by Quantum Galaxies Corp        ###
##           (2023,2024,2025)                 ##
################################################

import numpy as np
import warnings
import tensorflow as tf
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from .. import Amplitude
from .. import Momentum

_XLA_SOLVER_CACHE = {}

def _get_xla_solver(dtype: tf.DType):
    """Returns a cached, single-trace XLA solver for `dtype` (tf.float64 or tf.complex128)."""
    if dtype in _XLA_SOLVER_CACHE:
        return _XLA_SOLVER_CACHE[dtype]

    real_dtype = dtype.real_dtype

    @tf.function(
        jit_compile=True,
        input_signature=[
            tf.TensorSpec(shape=[None, None], dtype=dtype),   # overlap_uu: [P, P]
            tf.TensorSpec(shape=[None, None], dtype=dtype),   # b_matrix:   [P, N_grid]
            tf.TensorSpec(shape=[], dtype=real_dtype),        # alpha (0D tensor, no float retracing!)
            tf.TensorSpec(shape=[], dtype=tf.bool),           # canonical_sign (0D bool tensor)
        ],
    )
    def _kernel(overlap_uu, b_matrix, alpha, canonical_sign):
        dim_size = tf.shape(overlap_uu)[0]
        eye = tf.linalg.eye(dim_size, dtype=dtype)

        safe_alpha = tf.maximum(alpha, tf.constant(1e-15, dtype=real_dtype))
        #A = overlap_uu + (tf.cast(safe_alpha, dtype) * eye)
        # 1. Enforce exact Hermitian symmetry (kills ~1e-16 asymmetry drift)
        overlap_sym = 0.5 * (overlap_uu + tf.linalg.adjoint(overlap_uu))
        A = overlap_sym + (tf.cast(safe_alpha, dtype) * eye)

        if True:
            # 2. Cholesky requires half the FLOPs of LU (1/3 R^3 vs 2/3 R^3) and keeps spectrum real
            chol = tf.linalg.cholesky(A)
            vec = tf.linalg.cholesky_solve(chol, b_matrix)
        else:
            # Solve A * vec = b_matrix on bucketed shape [P, P]
            vec = tf.linalg.solve(A, b_matrix)

        # NaN-proof L2 row normalization
        sq_norms = tf.math.reduce_sum(tf.math.square(tf.math.abs(vec)), axis=1, keepdims=True)
        norms_real = tf.math.sqrt(tf.maximum(sq_norms, tf.constant(0.0, dtype=real_dtype)))

        eps = tf.constant(1e-30, dtype=real_dtype)
        alive = norms_real > eps

        safe_denom = tf.cast(tf.where(alive, norms_real, tf.ones_like(norms_real)), dtype=dtype)
        component_target = tf.where(alive, vec / safe_denom, tf.zeros_like(vec))
        amplitude_target = tf.cast(tf.where(alive, norms_real, tf.zeros_like(norms_real)), dtype=dtype)

        # Optional canonical sign/phase gauge (tf.cond avoids Python-bool retracing)
        def _apply_gauge():
            abs_vec = tf.math.abs(vec)
            peak_idx = tf.math.argmax(abs_vec, axis=1, output_type=tf.int32)
            peak_val = tf.gather(vec, peak_idx, axis=1, batch_dims=1)[:, tf.newaxis]
            peak_abs = tf.math.abs(peak_val)

            safe_peak_abs = tf.cast(tf.where(peak_abs > eps, peak_abs, tf.ones_like(peak_abs)), dtype=dtype)
            unit_phase = tf.where(
                peak_abs > eps,
                peak_val / safe_peak_abs,
                tf.ones_like(peak_val, dtype=dtype),
            )
            return component_target * tf.math.conj(unit_phase), amplitude_target * unit_phase

        return tf.cond(
            canonical_sign,
            _apply_gauge,
            lambda: (component_target, amplitude_target),
        )

    _XLA_SOLVER_CACHE[dtype] = _kernel
    return _kernel

@staticmethod
def _xla_solve_and_normalize(overlap_uu, b_matrix, alpha, canonical_sign=True):
        dtype = overlap_uu.dtype
        real_dtype = dtype.real_dtype

        # Current active rank R (known eagerly in iterate() right before calling XLA)
        r = int(overlap_uu.shape[0])
        if r == 0:
            return b_matrix[:0], tf.zeros((0, 1), dtype=dtype)

        # Round R up to next power-of-2 bucket (minimum 4 or 8 so tiny ranks share 1 kernel)
        bucket_r = max(8, 1 << (r - 1).bit_length())
        pad_r = bucket_r - r

        if pad_r > 0:
            # Pad overlap_uu to [bucket_r, bucket_r] with zeros, then put 1.0 on the padded diagonal
            # Block-diagonal [A, 0; 0, I] leaves the top R rows mathematically unchanged!
            uu_pad = tf.pad(overlap_uu, [[0, pad_r], [0, pad_r]])
            diag_mask = tf.concat(
                [tf.zeros(r, dtype=dtype), tf.ones(pad_r, dtype=dtype)],
                axis=0,
            )
            uu_bucket = uu_pad + tf.linalg.diag(diag_mask)

            # Pad b_matrix rows to [bucket_r, N_grid] with zeros
            b_bucket = tf.pad(b_matrix, [[0, pad_r], [0, 0]])
        else:
            uu_bucket = overlap_uu
            b_bucket = b_matrix

        # Convert Python scalars to 0D tensors so input_signature never retraces on new alpha values
        alpha_t = tf.convert_to_tensor(alpha, dtype=real_dtype)
        sign_t = tf.convert_to_tensor(canonical_sign, dtype=tf.bool)

        solver = _get_xla_solver(dtype)
        comp_padded, amp_padded = solver(uu_bucket, b_bucket, alpha_t, sign_t)

        # Slice back down to the true active rank R (zero-copy view in TF)
        return comp_padded[:r], amp_padded[:r]

class Vector :
    def __init__(self):
        self.components = []
    
    def dict_lattices(self):
        return { space  : self.components[space].lattice for space in self.dims(True) }

    def lattices(self):
        return [ self.components[space].lattice for space in self.dims(True) ]

    def set_lattices(self, lattices):
        for i, l in zip(range(1, len(self.components)), lattices):
            self.components[i].lattice = l
            self.components[i].spacing = l[1]-l[0]
        return self

    def __len__(self):
        """
        Returns the number of ranks (rows).
        Triggered when you call len(my_vector).
        """
        if not self.components:
            return 0
        # The number of ranks is simply the length of the first component
        return len(self.components[0])

    def dist( self, other):
        return tf.math.sqrt(tf.math.abs(self.dot(self) + other.dot(other) - self.dot(other) - other.dot(self)))

    def n_dist( self, other):
        a = self.mul(1/self.n())
        b = other.mul(1/other.n())
        return tf.math.sqrt(tf.math.abs(a.dot(b) + b.dot(b) - a.dot(b) - b.dot(a)))


    def ld1(self):
        return tf.math.reduce_sum(tf.math.abs(self[0]))

    def ld2(self):
        return tf.math.sqrt(tf.math.reduce_sum(tf.math.abs(self[0])**2))
    
    def n(self):
        return tf.math.abs(tf.math.sqrt(tf.math.abs(self.dot(self))))

    def boost(self):
        transforms =[[]]+ [Momentum ( contents = self[d] ,lattice = self.components[d].lattice ).set_boost().transform for d in self.dims(True)]
        new = Vector()
        new.components = [self.components[d].set_boost(transform = transforms[d]).boost() for d in self.dims(False)]
        return new
        
    def unboost(self):
        new = Vector()
        new.components += [self.components[d].unboost() for d in self.dims(False)] 
        return new    
    
    def dot(self, other, another = None, norm_ = False, exclude_dim : int = -1 , sum_ = True, check_flag = False):
        """
        inner product Euclidiean between v and u in [R]**N, same as (canonRanks)* N*[R]

        norm_=True will not include dim=0
        """
        assert isinstance(other, Vector)
        if (len(self)>0) and (len(other)>0):
            def innert(vector1, vector2):
                uv = []
                for dim in vector1.dims(norm_):
                    if dim != exclude_dim:
                      uv += [tf.matmul(vector1[dim],vector2[dim], transpose_b = True)]
                if check_flag:
                    if any(tf.reduce_any(tf.math.is_nan(tensor)) for tensor in uv):
                        print("Warning: NaN detected in inner product components!")
                return tf.math.reduce_prod(tf.convert_to_tensor(uv),axis=0)

            def innert2(vector1, vector2, vector3):
                uv = []
                for dim in vector1.dims(norm_):
                    if dim != exclude_dim:
                        # Stays 100% in TensorFlow/GPU, zero outer products: result shape [R1, R2 * R3]
                        overlap_3 = tf.einsum("in,jn,kn->ijk", vector1[dim], vector2[dim], vector3[dim])
                        uv.append(tf.reshape(overlap_3, [tf.shape(vector1[dim])[0], -1]))                
                return tf.math.reduce_prod(tf.convert_to_tensor(uv),axis=0)
            if another is None:
                uv = innert(self,other)
            else:
                uv = innert2(self,other,another)
            if sum_:
                return tf.math.reduce_sum(uv)
            else:
                return tf.convert_to_tensor(uv)
        else:
            return tf.constant(0., dtype = tf.float64)

    def ref(self ) :
        other = Vector()
        other.components = self.components
        return other

    def copy(self, norm_:bool =False, threshold:float = 0.):
        new = Vector()
        if not self.components:
            return new
        if len(self) == 0:
            return new
        components = [self.components[0].copy()]
        for d in self.dims(True):
            components += [self.components[d].copy()]
        new.components = components
        if norm_:
           return new.balance(threshold)
        return new
        
    def balance_old(self, threshold = 0.):
        ranks = Vector()
        for i,rank in enumerate(self):
            amp = rank.n()
            if (tf.math.is_nan(amp) or (amp == 0.)).numpy() and (i == 0):
                ## sometimes i pass in a single zero term
                content = [Amplitude(a=0)]
                for d in self.dims(True):
                    content += [rank.components[d].flat()]
            else:
                if tf.math.abs(amp) < threshold:
                    continue
                else:
                    content = [Amplitude(a = amp)] 
                for d in self.dims(True):
                    content += [rank.components[d].normalize()]
            new = Vector()
            new.components = content
            if rank.dot(new) > 0 :
                ranks += new
            else:
                ranks += new.mul(-1.0)
        return ranks

    def balance(self, threshold: float = 0.0):
        """
        Batched, zero-loop rank normalization and pruning.
        Normalizes every Momentum mode across all R ranks simultaneously, folds
        positive mode norms directly into Amplitude (preserving exact sign/phase),
        and prunes negligible ranks in one device mask.
        """
        if not self.components or len(self) == 0:
            return Vector()

        # Existing signed (float64) or complex (complex128) amplitudes: shape [R, 1]
        amps = tf.convert_to_tensor(self.components[0].values())
        if len(amps.shape) == 1:
            amps = tf.expand_dims(amps, axis=1)

        amp_dtype = amps.dtype
        real_dtype = amp_dtype.real_dtype
        eps = tf.constant(1e-30, dtype=real_dtype)

        valid_dims = self.dims(True)
        normed_momenta = []

        # Track cumulative positive scale across all spatial/momentum dimensions: shape [R, 1]
        total_scale = tf.ones((tf.shape(amps)[0], 1), dtype=real_dtype)
        all_modes_alive = tf.ones((tf.shape(amps)[0], 1), dtype=tf.bool)

        for d in valid_dims:
            raw_vals = tf.convert_to_tensor(self.components[d].values())  # shape [R, N_d]

            # Use self[d] to compute exact 1D self-overlap <phi_{r,d} | phi_{r,d}> so spacing/metric
            # conventions match Vector.dot() and Momentum.normalize() automatically.
            # (If self[d] conjugates complex rows while raw_vals does not, use tf.math.abs(self[d])**2.)
            weighted_vals = tf.convert_to_tensor(self[d])
            sq_norms = tf.math.reduce_sum(
                tf.math.square(tf.math.abs(weighted_vals)),
                axis=1,
                keepdims=True,
            )

            # Guard against NaNs or tiny negative rounding fuzz before sqrt
            finite_row = tf.math.is_finite(sq_norms)
            clean_sq = tf.where(finite_row, tf.maximum(sq_norms, tf.constant(0.0, dtype=real_dtype)), tf.zeros_like(sq_norms))
            mode_norms = tf.math.sqrt(clean_sq)  # strictly real >= 0, shape [R, 1]

            mode_alive = finite_row & (mode_norms > eps)
            all_modes_alive = all_modes_alive & mode_alive

            # Safe denominator: put 1.0 in dead rows so XLA/TF divides 0/1 instead of 0/0 -> NaN
            safe_denom = tf.cast(
                tf.where(mode_alive, mode_norms, tf.ones_like(mode_norms)),
                dtype=raw_vals.dtype,
            )
            normed_rows = tf.where(mode_alive, raw_vals / safe_denom, tf.zeros_like(raw_vals))

            total_scale = total_scale * mode_norms
            normed_momenta.append(
                Momentum(lattice=self.components[d].lattice, contents=normed_rows)
            )

        # Fold positive mode scales into signed/complex amplitudes; zero out dead/NaN rows
        amp_finite = tf.math.is_finite(tf.math.abs(amps))
        row_valid = all_modes_alive & amp_finite
        balanced_amps = tf.where(
            row_valid,
            amps * tf.cast(total_scale, dtype=amp_dtype),
            tf.zeros_like(amps),
        )

        # Optional canonical sign/phase gauge across dimensions (keeps Momentum peaks > 0
        # so collinear +phi and -phi ranks have identical Momentum rows for KMeans / dedup!)
        for idx, d in enumerate(valid_dims):
            m_vals = normed_momenta[idx].values()
            abs_m = tf.math.abs(m_vals)
            peak_idx = tf.math.argmax(abs_m, axis=1, output_type=tf.int32)
            peak_val = tf.gather(m_vals, peak_idx, axis=1, batch_dims=1)[:, tf.newaxis]
            peak_abs = tf.math.abs(peak_val)

            has_peak = peak_abs > eps
            safe_peak = tf.cast(tf.where(has_peak, peak_abs, tf.ones_like(peak_abs)), dtype=m_vals.dtype)
            unit_phase = tf.where(has_peak, peak_val / safe_peak, tf.ones_like(peak_val, dtype=m_vals.dtype))

            # Rotate Momentum row by conj(unit_phase) and multiply Amplitude by unit_phase
            fixed_rows = m_vals * tf.math.conj(unit_phase)
            normed_momenta[idx] = Momentum(lattice=self.components[d].lattice, contents=fixed_rows)
            balanced_amps = balanced_amps * tf.cast(unit_phase, dtype=amp_dtype)

        # Batched threshold mask (1D boolean tensor of length R)
        effective_floor = max(float(threshold), 1e-30)
        keep_mask = tf.reshape(row_valid & (tf.math.abs(balanced_amps) >= effective_floor), [-1])

        n_before = int(balanced_amps.shape[0])
        surviving_amps = tf.boolean_mask(balanced_amps, keep_mask)
        n_after = int(surviving_amps.shape[0])

        # Preserve your single-zero-term fallback when a vector collapses to 0
        if n_after == 0:
            zero_vec = Vector()
            zero_content = [Amplitude(a=0)]
            for d in valid_dims:
                lat = self.components[d].lattice
                n_grid = len(lat)
                flat_zero = tf.zeros((1, n_grid), dtype=self.components[d].values().dtype)
                # Uses Momentum(..., contents=...) directly, or call .flat() on a 1-row slice if .flat() sets ones!
                zero_content.append(Momentum(lattice=lat, contents=flat_zero))
            zero_vec.components = zero_content
            return zero_vec

        # Avoid extra boolean_mask copies if every single rank survived!
        pruned_any = n_after < n_before
        out = Vector()
        out.components = [
            Amplitude(contents=surviving_amps if pruned_any else balanced_amps)
        ] + [
            Momentum(
                lattice=m.lattice,
                contents=tf.boolean_mask(m.values(), keep_mask) if pruned_any else m.values(),
            )
            for m in normed_momenta
        ]
        return out

    def mul(self, m , norm_ = False):
        other = self.copy()
        other.components[0] *= m
        return other

    @staticmethod
    def _mode_overlap(vec_a, vec_b, dim: int) -> tf.Tensor:
        """
        Computes the 1D mode Gram matrix <vec_a[dim] | vec_b[dim]> of shape [len(vec_a), len(vec_b)],
        matching Vector.dot() conventions exactly.
        """
        # Uses vec[dim] so any spacing/boost/conjugation logic in __getitem__ is preserved.
        # Note: If vec_a[dim] does NOT pre-conjugate complex tensors, switch transpose_b=True
        # to adjoint_b=True so complex inner products remain Hermitian.
        a_d = vec_a[dim]
        b_d = vec_b[dim]
        if a_d.dtype.is_complex:
            # If your __getitem__ already conjugates one side, keep transpose_b=True;
            # if __getitem__ returns raw complex tensors, adjoint_b=True conjugates b_d properly.
            return tf.matmul(a_d, b_d, transpose_b=True)
        return tf.matmul(a_d, b_d, transpose_b=True)

    @staticmethod
    def _prod_excluding(gram_dict: dict[int, tf.Tensor], exclude_dim: int, shape, dtype: tf.DType) -> tf.Tensor:
        """
        Multiplies cached [R_a, R_b] mode overlap matrices across all dimensions except `exclude_dim`.
        Handles 1D vectors (where excluding target_dim leaves an empty product -> all ones) cleanly.
        """
        other_mats = [mat for d, mat in gram_dict.items() if d != exclude_dim]
        if not other_mats:
            return tf.ones(shape, dtype=dtype)
        if len(other_mats) == 1:
            return other_mats[0]
        return tf.math.reduce_prod(tf.stack(other_mats, axis=0), axis=0)

    def _build_gram_cache(self, other) -> tuple[dict[int, tf.Tensor], dict[int, tf.Tensor]]:
        """
        Precomputes 1D overlap matrices once before a multi-sweep learn() loop.
        Cost: 2 * D matmuls total.
        """
        valid_dims = self.dims(True)
        g_uu = {d: self._mode_overlap(self, self, d) for d in valid_dims}
        g_uv = {d: self._mode_overlap(self, other, d) for d in valid_dims}
        return g_uu, g_uv

    def iterate(
        self,
        other,
        alpha: float,
        target_dim: int,
        signage_test: bool = False,
        threshold: float = 0.0,
        _gram_cache: tuple[dict[int, tf.Tensor], dict[int, tf.Tensor]] | None = None,
        _direct_dim: bool = False,
    ):
        u = self   # train
        v = other  # origin

        if len(u) == 0 or len(v) == 0:
            self.components = []
            return self

        valid_dims = self.dims(True)
        if not _direct_dim:
            target_dim = (target_dim % len(valid_dims)) + 1

        # 1. OBTAIN EXCLUDED-MODE OVERLAPS (From O(1) cache if inside learn(), else fallback to dot())
        if _gram_cache is not None:
            g_uu, g_uv = _gram_cache
            sample_mat = next(iter(g_uu.values()))
            dtype = sample_mat.dtype
            overlap_uu = self._prod_excluding(g_uu, target_dim, (len(u), len(u)), dtype)
            overlap_uv = self._prod_excluding(g_uv, target_dim, (len(u), len(v)), dtype)
        else:
            overlap_uu = u.dot(u, norm_=True, exclude_dim=target_dim, sum_=False)
            overlap_uv = u.dot(v, norm_=True, exclude_dim=target_dim, sum_=False)

        # Construct RHS: B = overlap_uv @ (v_amp * v_target_dim)
        v_mult = tf.multiply(v.components[0].values(), v.components[target_dim].values())
        b_matrix = tf.linalg.matmul(overlap_uv, v_mult, transpose_b=False)

        # 2. FIRE THE FUSED XLA KERNEL
        component_target, amplitude_target = _xla_solve_and_normalize(
            overlap_uu, b_matrix, alpha
        )

        # 3. VECTORIZED BEYLKIN-MOHLENKAMP PRUNING
        amp_1d = tf.reshape(amplitude_target, [-1])
        # Floor at 1e-30 even when threshold == 0.0 so strictly dead zero-norm ranks don't linger
        effective_threshold = max(float(threshold), 1e-30)
        survivor_mask = tf.math.abs(amp_1d) >= effective_threshold

        # Check if all ranks vanished or if any ranks were pruned
        n_before = int(amp_1d.shape[0])
        final_amplitudes = tf.boolean_mask(amplitude_target, survivor_mask)
        n_after = int(final_amplitudes.shape[0])

        if n_after == 0:
            self.components = []
            if _gram_cache is not None:
                _gram_cache[0].clear()
                _gram_cache[1].clear()
            return self

        pruned_any = n_after < n_before
        final_components = (
            tf.boolean_mask(component_target, survivor_mask) if pruned_any else component_target
        )

        # 4. REPACK SOPY OBJECTS (Skip boolean_mask copy on untouched dims if nothing was pruned!)
        for space in valid_dims:
            if space != target_dim:
                if pruned_any:
                    surviving_tensors = tf.boolean_mask(self.components[space].values(), survivor_mask)
                    self.components[space] = Momentum(
                        lattice=self.components[space].lattice,
                        contents=surviving_tensors,
                    )
            else:
                self.components[target_dim] = Momentum(
                    lattice=self.components[target_dim].lattice,
                    contents=final_components,
                )

        self.components[0] = Amplitude(contents=final_amplitudes if pruned_any else amplitude_target)

        # 5. INCREMENTAL GRAM CACHE UPDATE (Only 2 matmuls instead of 2*(D-1)!)
        if _gram_cache is not None:
            g_uu, g_uv = _gram_cache
            if pruned_any:
                # Filter rows & cols of non-target cached Gram matrices in O(R^2) without touching N_grid!
                for d in valid_dims:
                    if d != target_dim:
                        g_uu_rows = tf.boolean_mask(g_uu[d], survivor_mask, axis=0)
                        g_uu[d] = tf.boolean_mask(g_uu_rows, survivor_mask, axis=1)
                        g_uv[d] = tf.boolean_mask(g_uv[d], survivor_mask, axis=0)

            # Recompute ONLY the single dimension that just changed
            g_uu[target_dim] = self._mode_overlap(self, self, target_dim)
            g_uv[target_dim] = self._mode_overlap(self, other, target_dim)

        return self

    def learn(
        self,
        other,
        iterate: int = 1,
        alpha: float = 1e-9,
        threshold: float = 0.0,
        signage_test: bool = False,
    ):
        assert isinstance(other, Vector)
        if len(other) == 0 or len(self) == 0:
            return Vector()

        train = self
        valid_dims = train.dims(True)

        # Build per-mode 1D overlap cache once across all sweeps
        gram_cache = train._build_gram_cache(other)

        for _ in range(iterate):
            for d in reversed(valid_dims):
                if len(train) == 0:
                    return Vector()
                train.iterate(
                    other=other,
                    alpha=alpha,
                    target_dim=d,
                    signage_test=signage_test,
                    threshold=threshold,
                    _gram_cache=gram_cache,
                    _direct_dim=True,
                )
        return train

    def Decompose(self, other, ambiguity_rate, alpha=1e-5, tune_rate=0.01, iterate=10,max_allowed_distance=2.0):
        """
        Full pipeline: Learns the input, conditionally tunes to target ambiguity, and reduces rank.
        """
        # Step 1: Update
        tolerance = ambiguity_rate * 0.1  # Set tolerance as a fraction of ambiguity rate
        update_dist, was_updated = self.update(other, learn_rate=alpha, tolerance=tolerance, iterate=iterate)
        
        # Step 2: Conditional Tune ("If it calls for it")
        # We define a tiny threshold to prevent micro-tuning if it is already close enough
        epsilon = ambiguity_rate * 0.05 # 5% of the ambiguity rate as a threshold for tuning
        if abs(update_dist - ambiguity_rate) > epsilon:
            tune_dist = self.tune(other, ambiguity_rate=ambiguity_rate, tune_rate=tune_rate)
            was_tuned = True
        else:
            # Skip tuning, pass the current distance forward
            tune_dist = update_dist
            was_tuned = False
            
        # Step 3: Reduce
        final_rank, reduction_error = self.reduce_to_target_distance(
            max_allowed_distance=max_allowed_distance, 
            iterations=iterate,
            ambiguity_rate=ambiguity_rate,
            tune_rate=tune_rate,
            alpha=alpha,
        )
        
        # Step 4: Rich Reporting
        return {
            "update_distance": update_dist,
            "was_updated": was_updated,
            "was_tuned": was_tuned,
            "post_tune_distance": tune_dist,
            "final_rank": final_rank,
            "reduction_error": reduction_error,
            "reduction_stable": reduction_error <= max_allowed_distance 
        }

    def update(self, input_vector, learn_rate, tolerance=0.0, iterate=1):
        """
        Standard update procedure with early stopping to reduce over-learning.
        """
        current_dist = self.dist(input_vector)
        
        if current_dist <= tolerance:
            return current_dist, False 
            
        self = self.learn(input_vector, alpha=learn_rate/100, iterate=iterate)
        return self.dist(input_vector), True

    def tune(self, input_vector, ambiguity_rate, tune_rate=0.01):
        """
        Tunes the vector state so that output.dist(input) ~ ambiguity_rate.
        """
        current_dist = self.dist(input_vector)
        dist_error = current_dist - ambiguity_rate
        effective_alpha = tune_rate * dist_error
        
        self = self.learn(input_vector, alpha=abs(effective_alpha), iterate=1)
        return self.dist(input_vector)

    def reduce_to_target_distance(self, max_allowed_distance, iterations=10, ambiguity_rate=0.1, tune_rate=0.01, alpha=1e-5):
        """
        Binary searches for the smallest Target Partition Size that keeps
        the reduction error (distance to original) <= max_allowed_distance.
        """
        current_rank = len(self)
        if current_rank <= 1:
            return current_rank, 0.0

        original_vector = self
        
        low = 1
        high = current_rank
        best_canon = current_rank
        best_reduced_vector = self
        final_dist = 0.0
        
        while low <= high:
            mid_canon = (low + high) // 2
            
            test_vector = original_vector.Fibonacci(
                canon=mid_canon, 
                iterate=iterations, 
                total_iterate=iterations,
                alpha=alpha,
                total_alpha=alpha,
                ambiguity_rate=ambiguity_rate,
                tune_rate=tune_rate,
                max_allowed_distance=2.0
            )
            if len(test_vector) == 0:
                current_dist = original_vector.n()
            else:
                current_dist = test_vector.n_dist(original_vector)
            
            if current_dist <= max_allowed_distance:
                # Acceptable error, save state, try smaller canon
                best_canon = mid_canon
                best_reduced_vector = test_vector
                final_dist = current_dist
                high = mid_canon - 1
            else:
                # Error too high, need larger canon
                low = mid_canon + 1
                
        self = best_reduced_vector
        return best_canon, final_dist
    
    # def fibonacci(self, canon, level = 0, iterate=25, total_iterate=10, alpha=1e-9, total_alpha=1e-9, threshold=0.):
    #     #written with help from gemini to form recursion, 3x tries makes perfect
    #     #copying original Andromeda codes intent
    #     # 1. THE BASE CASE (Bottom of the tree)
    #     # If we only want 1 canon (or the data is too small to split), stop dividing.
    #     if canon <= 1 or len(self) <= 1:
    #         Y = Vector()
    #         # Decompose this specific chunk of data
    #         stats = Y.Decompose(self, alpha=alpha, iterate=iterate, ambiguity_rate=ambiguity_rate, tune_rate=tune_rate)
    #         return Y

    #     # 2. THE RECURSIVE CASE (The "Doubling" step)
    #     Y = Vector()
                
    #     # We always split into exactly 2 at this level.
    #     # This creates the 2 -> 4 -> 8 -> 16 doubling effect as it recurses.
                
    #     for all_ranks in self.set(partition=2):
    #         reduced_ranks = all_ranks.fibonacci(
    #             canon=canon // 2 + i * ( canon % 2 ) , 
    #             level = level+1,
    #             iterate=iterate, 
    #             total_iterate=total_iterate, 
    #             alpha=alpha, 
    #             total_alpha=total_alpha, 
    #             threshold=threshold
    #         )
    #         # Combine the results from the two branches
    #         Y += reduced_ranks
    #     # 3. MERGE & LEARN
    #     # As the branches merge back together, Y learns the combined T
    #     return Y.learn(self, iterate=total_iterate, alpha=total_alpha, threshold=threshold)
            
    def Fibonacci(self, canon=None, ambiguity_rate = 0.1, level = 0, iterate=10, total_iterate=3, alpha=1e-9, total_alpha=1e-9, tune_rate=0.01, max_allowed_distance=2.0, max_level=10):
        if level > max_level:
            print(f"Recursion safety limit reached at level {level}! Breaking out.")
            return self    
        if canon is None:
            canon = len(self)
        self_clean = self.compress_duplicates(collinear_tol=1e-10)
        if len(self_clean) <= 1:
            return self_clean
        if self.n() < ambiguity_rate:
            if len(self)>0:
                if canon is not None:
                    return self.max(canon)
                else:
                    return self.max(1)
            else:
                return self
        # 1. THE BASE CASE (Bottom of the tree)
        if canon <= 1 or len(self) <= 1:
            Y = self.max(max(1,canon))
            stats = Y.Decompose(self, alpha=alpha, iterate=iterate, ambiguity_rate=ambiguity_rate, tune_rate=tune_rate)
               
            return Y
        
        # 2. THE RECURSIVE CASE (The "Doubling" step)
        Y = Vector()
                
        for i, all_ranks in enumerate(self.set(partition=2)):
            if len(all_ranks) > 0:
                reduced_ranks = all_ranks.Fibonacci(
                    canon=max(1, canon // 2 + i * (canon % 2)), 
                    level=level + 1,
                    iterate=iterate, 
                    total_iterate=total_iterate, 
                    alpha=alpha, 
                    total_alpha=total_alpha, 
                    ambiguity_rate=ambiguity_rate,
                    tune_rate=tune_rate,
                )
                Y += reduced_ranks

        # 3. MERGE & LEARN
        stats = Y.Decompose(self, ambiguity_rate=ambiguity_rate, tune_rate=tune_rate, iterate=total_iterate, alpha=total_alpha, max_allowed_distance=max_allowed_distance)
        
        #print("ambiguity_rate", ambiguity_rate, self.dist(Y))
        return Y


    def dims(self, norm = True):
        """
        an iterator for N 
    
        norm == False will loop over Weights as well...
        """
        if self.components == []:
            return list(range(norm==True,1))
        else:
            return list(range(norm==True, len(self.components)))


    def __getitem__(self, d):
        """
        Now pulls out a complete DIMENSION component on demand.
        my_vector[0] -> The entire Amplitude component object
        my_vector[1] -> The entire Momentum axis component object
        """

        if d < 0 or d >= len(self.dims(False)):
            print(f"Attempted to access dimension index {d}, but valid range is 0 to {len(self.dims(False))-1}")
            raise IndexError("Vector dimension index out of range")
            
        # Simply return the component object sitting at that dimension index
        try:
            return self.components[d].values()
        except Exception as e:
            print(f"Error accessing dimension {d}: {e}")
            raise

    # def __getitem__(self, r):
    #     """
    #     LAZY EVALUATION: Generates the r-th rank state across all dimensions on demand.
    #     Triggered when you do my_vector[r] or iterate: `for rank in my_vector:`
    #     """
    #     if r < 0 or r >= len(self):
    #         raise IndexError("Vector rank index out of range")
            
    #     # Slices the r-th rank from every column component only when requested
    #     return [comp[r] for comp in self.components]

    def __imul__(self, m):
        self.components[0] *= m
        return self

    def __add__(self, other):
        assert isinstance(other, Vector)
        assert (self.components == []) or(other.components == []) or (len(self.components) == len(other.components)), "Dimension mismatch"
        
        if self.components == []:
            return other
        if other.components == []:
            return self

        new = Vector()
        # Pair up each dimension (Amp with Amp, MomX with MomX) and add them
        for d in range(len(self.components)):
            # Sopy's Component.add() concatenates or sums the tensors
            combined_comp = self.components[d].copy().add(other.components[d])
            new.components.append(combined_comp)
        return new
    
    def __iadd__(self,other):
        return self + other

    def __isub__(self,other):
        return self-other

    def __sub__(self,other):
        if len(other) == 0:
            return self
        if len(self) == 0:
            return Vector()
        kmeans = KMeans(n_clusters=min(len(self), len(other)+1), random_state=42, n_init="auto")
        M = (self+other).dot(other, sum_ = False)
        kmeans.fit(M)
        new = Vector()
        for ic, canon in enumerate(self):
            if kmeans.labels_[ic] not in kmeans.labels_[len(self):] :
                new += canon
        return new

    def max(self, canon = 1):
        """
        max
                
        Returns the maximum absolute value Momentum up to 'num' elements.
        """

        # Guard clause: Check if the vector is empty
        if len(self) == 0:
            raise ValueError("Cannot call max() on an empty Vector.")


        new = Vector()
        # Get the sorting indices directly from TensorFlow
        sorted_indices = tf.argsort((tf.math.abs(self[0])), axis=0, direction='ASCENDING')[-canon:]
        for i, one in enumerate(self.iter_all()):
            if i in sorted_indices:  # Check if the index is in the top 'num' indices
                new += one
        if len(new)==0:
            return one
        return new

    def min(self, canon = 1):
        """
        min
                
        Returns the minimum absolute value Momentum up to 'num' elements.
        """
        new = Vector()
        # Get the sorting indices directly from TensorFlow
        sorted_indices = tf.argsort((tf.math.abs(self[0])), axis=0, direction='ASCENDING')[-canon:]
        self.set_partition = False
        for i, one in enumerate(self):
            if i in sorted_indices:  # Check if the index is in the top 'num' indices
                new += one
        return new
    
    def gaussian(self, a:float, positions, sigmas, ls, lattices):
        """
        Generates a multi-dimensional Gaussian wave packet vector.
        Each element in positions/sigmas/ls/lattices represents a single spatial axis.
        """
        # Ensure that every tracking list has exactly 1 entry per spatial dimension
        lens = [len(x) for x in [ls, positions, sigmas, lattices]]
        assert min(lens) == max(lens), "Spatial coordinate array lengths must match!"
        
        # 1. Initialize with your scaled Amplitude component
        v = [Amplitude(a=a)]
        
        # 2. Iterate dynamically over each dimension axis (X, Y, Z...)
        for d, (l, position, sigma, lattice) in enumerate(zip(ls, positions, sigmas, lattices)):
            # Instantiate a clean, dedicated Momentum column for this specific axis
            mom_axis = Momentum(lattice=lattice)
            # Compute the 1D gaussian slice for this axis
            mom_axis.gaussian(position=position, sigma=sigma, l=l)
            # Append this column component to your dimension tracking list
            v.append(mom_axis)
            
        # 3. Assemble your new state vector
        new = Vector()
        new.components = v
        
        # 4. Mathematically unify it with your current state via your component-wise __add__
        return self + new
    def set(self,partition):
        self.set_partition = True
        self.partition = partition
        return self
    
    def iter_all(self):
        self.set_partition = False
        return self

    def __iter__(self):
       
        try:
            self.partition
        except:
            self.partition = len(self)
            self.set_partition = False

        # 1. Handle standard initialization variables cleanly
        self.index = 0
        
        if not self.set_partition:
            # If partitioning isn't requested, labels are just sequential indices
            self.labels = list(range(len(self)))
            return self
        else:
            # 2. Fit K-Means on your overlap dot-product matrix
            # Ensure your .dot() method returns a numpy array compatible with sklearn
            try:

                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message=r"Number of distinct clusters.*",
                        category=ConvergenceWarning,
                    )
                    overlap_matrix = self.dot(self, sum_=False)
                    kmeans = KMeans(n_clusters=self.partition, random_state=42, n_init="auto")
                    kmeans.fit(overlap_matrix)
                    
                    self.labels = kmeans.labels_
                    return self
            except:
                self.labels = [0]
                return self

    def __next__(self):
        # 3. Strict termination guard
        # Stop when the current cluster index reaches the requested number of partitions
        if self.index >= self.partition:
            raise StopIteration
            
        # 4. Find all row/rank indices that belong to the current cluster
        target_indices = [i for i, label in enumerate(self.labels) if label == self.index]
        
        # If a specific cluster turned out empty, advance and try again
        if not target_indices:
            self.index += 1
            if self.index >= self.partition:
                raise StopIteration
            return self.__next__()

        # 5. Build the sub-sliced Vector cleanly using pure TensorFlow gathering
        cluster_vector = Vector()
        
        for comp in self.components:
            # Create a copy of the component shell (Amplitude or Momentum)
            sub_comp = comp.copy()
            # Safely gather ONLY the rows belonging to this cluster in a single C++ step
            sub_comp.contents = tf.gather(comp.values(), target_indices, axis=0)
            cluster_vector.components.append(sub_comp)
            
        # Move the needle forward for the next iteration
        self.index += 1
        return cluster_vector   
    
    def delta(self, a:float , positions  , spacings, lattices  ):
        lens = [ len(x) for x in [positions,spacings, lattices]]
        assert min(lens) == max(lens)
        v =  [ Amplitude(a) ]
        for d,(position, spacing, lattice) in enumerate(zip( positions, spacings, lattices)):
             v +=[ Momentum(lattice = lattice).delta(position = position,spacing = spacing)]
        new = Vector()
        new.components = v
        return self + new
    
    # def resample(self, partition, lattices2 ):
    #     ve = Vector()
    #     for rank in self.set(partition):
    #         rank2 = {0:rank[0]}
    #         dict_lattices2 = {}
    #         for space, lattice2 in zip(self.dims(True), lattices2):
    #             rank2[space] = rank.contents[0][space].resample( lattice2 ).contents
    #             dict_lattices2[space] = lattice2
    #         ve += Vector().transpose( rank2 , dict_lattices2 )
    #     return ve
    
    # def flat(self, lattices ):
    #     v =  [ Amplitude(1) ]

    #     for lattice in lattices:
    #          v +=[ Momentum(lattice = lattice).flat()]
    #     self.contents += [v]
    #     return self

    def sample(self, num_samples ):
        sample_ranks = Amplitude( contents = self[0] ).sample( num_samples ) 
        return tf.convert_to_tensor([ [ self.components[d][r].sample(sample_rank=0,num_samples=1) for d in self.dims() ] for r in sample_ranks ])


    def transpose(self, tl, lattices_dict):
        """
        Inputs a dictionary with integer keys, 0 = amplitude.
        Returns a lazy-evaluated Vector object.
        """
        # 1. Safely extract Amplitude (Key 0)
        amplitude_comp = Amplitude(contents=tl[0])
        # 2. Extract Momentum components in strict sorted order
        momentum_comps = [
            Momentum(contents=tl[key], lattice=lattices_dict[key]) 
            for key in sorted(tl.keys()) if key != 0
        ]
        # 3. Assemble the core dimensions (these are your "columns")
        comps = [amplitude_comp] + momentum_comps   
        
        # 4. Pass the columns directly to the Vector
        other = Vector()
        other.components = comps
        
        return other


    ##### ADDED

    def load( self, components ):
        self.components = components
        return self

    def trace( self, tr_dims ):
        """
        trace over dimensions specified
        """
        tl = {}
        for space in self.dims(False):
            if space not in tr_dims:
                tl[space] = self[space]
        return self.transpose(tl)

    def render1( self ):
        """
        report 1d 
        """
        assert self.dims() == [1]
        d =  self.decompose(1)
        return (d[1] * d[0])[0]

    def iterate_old(self, other, alpha:float, target_dim:int, signage_test:bool = False, threshold:float = 0.):
        u = self  # train
        v = other # origin
        target_dim = (target_dim % len(self.dims(True))) + 1
        
        # 1. EXTRACT RAW TENSORS (Object-heavy prep before XLA)
        # We assume u.dot() handles the SoPy object traversal and returns a raw tf.Tensor.
        overlap_uu = u.dot(u, norm_=True, exclude_dim=target_dim, sum_=False)
        overlap_uv = u.dot(v, norm_=True, exclude_dim=target_dim, sum_=False)
        
        # Construct the 'B' matrix for the solver: B = overlap_uv * (v[0] * v[target_dim])
        v_mult = tf.multiply(v.components[0].values(), v.components[target_dim].values()) # Assuming values() gets the tensor
        b_matrix = tf.linalg.matmul(overlap_uv, v_mult, transpose_b=False)

        # 2. FIRE THE XLA KERNEL
        # The CPU stops here, GPU executes the fused Tikhonov + Solve + Normalize
        component_target, amplitude_target = _xla_solve_and_normalize(
            overlap_uu, b_matrix, alpha
        )

        # 3. VECTORIZED BEYLKIN-MOHLENKAMP PRUNING (No Python Loops)
        # Squeeze amplitude to 1D for masking: shape [rank]
        amp_1d = tf.reshape(amplitude_target, [-1])    
    
        # Create a boolean mask of survivors (True if >= threshold, False if pruned)
        survivor_mask = tf.math.abs(amp_1d) >= threshold
        
        # Apply mask natively in VRAM (drops rows instantly)
        final_amplitudes = tf.boolean_mask(amplitude_target, survivor_mask)
        final_components = tf.boolean_mask(component_target, survivor_mask)

        # 4. REPACK SOPY OBJECTS
        # Update the non-target dimensions by applying the exact same survivor mask
        for space in self.dims(True):
            if space != target_dim:
                # We use boolean_mask instead of gather/indices_to_remove. It's faster.
                surviving_tensors = tf.boolean_mask(self.components[space].values(), survivor_mask)
                self.components[space] = Momentum(
                    lattice=self.components[space].lattice, 
                    contents=surviving_tensors
                )
            else:
                self.components[target_dim] = Momentum(
                    lattice=self.components[target_dim].lattice, 
                    contents=final_components
                )
                
        self.components[0] = Amplitude(contents=final_amplitudes)
        
        return self

    def learn_old(self, other , iterate = 1, alpha = 1e-9, threshold=0., signage_test : bool = False):
        assert isinstance(other, Vector)
        if (len(other) == 0) or ( len(self) == 0 ) :
            return Vector()
        
        train = self
        valid_dims = train.dims(True) # Get actual dimensions (e.g., [1, 2, 3])
        # Loop explicitly through your sweep passes
        for step in range(iterate):
            # Sweep backwards through actual dimension indices cleanly
            for d in reversed(valid_dims):
                train.iterate_old(
                    other=other, 
                    alpha=alpha, 
                    target_dim=d, 
                    signage_test=signage_test, 
                    threshold=threshold
                )
        return train

    def compress_duplicates(
        self,
        collinear_tol: float = 1e-11,
        amp_threshold: float = 0.0,
    ):
        """
        Algebraically merges identical or collinear SoP ranks (where |<Phi_i | Phi_j>| >= 1 - collinear_tol)
        in O(R^2) without ALS iterations. Also drops cancelling pairs (e.g. +g - g -> 0).
        """
        if not self.components or len(self) <= 1:
            return self.copy()

        # 1. Normalize all mode rows so <Phi_i | Phi_i> == 1 across every rank
        v = self.balance(threshold=amp_threshold)
        r = len(v)
        if r <= 1:
            return v

        # 2. Normalized mode-only Gram matrix: G[i, j] = <Phi_i | Phi_j>, shape [R, R]
        G = v.dot(v, norm_=True, sum_=False)
        G_np = G.numpy()

        # Collinearity mask: |G_ij| >= 1 - collinear_tol
        # Using a greedy leader assignment ensures transitive grouping without chaining drift:
        # every member j in a group is directly within `collinear_tol` of its leader `rep`.
        is_collinear = np.abs(G_np) >= (1.0 - collinear_tol)

        assigned = np.zeros(r, dtype=bool)
        leaders = []
        # Build sparse-like projection weights P of shape [R_unique, R]:
        # Each rank j contributes G[leader, j] * amp[j] to its assigned leader!
        # (Note: if v.dot(a, b) conjugates `b` instead of `a`, use G_np[j, i] or np.conj(G_np[i, j]).)
        proj_rows = []

        for i in range(r):
            if assigned[i]:
                continue
            # All unassigned ranks collinear with leader `i` (always includes `i` itself)
            members = (~assigned) & is_collinear[i]
            assigned[members] = True
            leaders.append(i)

            row_weights = np.zeros(r, dtype=G_np.dtype)
            # Diagonal G[i, i] is 1.0; off-diagonal G[i, j] carries exact +/-1 sign or exp(i*theta) phase
            row_weights[members] = G_np[i, members]
            proj_rows.append(row_weights)

        # Fast exit: if every rank is already distinct, return balanced vector untouched
        if len(leaders) == r:
            return v

        # 3. Fold amplitudes via single matmul: new_amps = P @ old_amps
        amps = tf.convert_to_tensor(v.components[0].values())
        if len(amps.shape) == 1:
            amps = tf.expand_dims(amps, axis=1)

        # Promote dtype smoothly if either G or amps is complex
        common_dtype = tf.experimental.numpy.result_type(G.dtype, amps.dtype)
        P_tf = tf.convert_to_tensor(np.stack(proj_rows, axis=0), dtype=common_dtype)
        merged_amps = tf.matmul(P_tf, tf.cast(amps, common_dtype))  # shape [R_unique, 1]

        # Cast back to real float64 if inputs were purely real
        if not self.components[0].values().dtype.is_complex and not G.dtype.is_complex:
            merged_amps = tf.cast(tf.math.real(merged_amps), self.components[0].values().dtype)

        leader_idx = tf.convert_to_tensor(leaders, dtype=tf.int32)

        # 4. Prune leaders whose amplitudes cancelled out (e.g. v - v -> 0!)
        effective_floor = max(float(amp_threshold), 1e-30)
        amp_1d = tf.reshape(merged_amps, [-1])
        keep_mask = tf.math.abs(amp_1d) >= effective_floor

        if not bool(tf.reduce_any(keep_mask)):
            # Clean single-zero-term fallback matching balance()
            zero_vec = Vector()
            valid_dims = v.dims(True)
            zero_content = [Amplitude(a=0)]
            for d in valid_dims:
                lat = v.components[d].lattice
                first_m = Momentum(lattice=lat, contents=v.components[d].values()[0:1])
                zero_content.append(first_m.flat())
            zero_vec.components = zero_content
            return zero_vec

        surviving_leaders = tf.boolean_mask(leader_idx, keep_mask)
        final_amps = tf.boolean_mask(merged_amps, keep_mask)

        # 5. Gather surviving basis rows once per dimension
        out = Vector()
        out.components = [Amplitude(contents=final_amps)] + [
            Momentum(
                lattice=v.components[d].lattice,
                contents=tf.gather(v.components[d].values(), surviving_leaders, axis=0),
            )
            for d in v.dims(True)
        ]
        return out