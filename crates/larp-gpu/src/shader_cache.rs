//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, by the translator
//! that translated it (the BLAKE3 of its sources and settings, [`build`]),
//! and by the rules by hash that apply to the container's program
//! (`larp_shader::emit::rules_for`), so a changed translator never serves
//! an old translation, one that did not change keeps its translations
//! through a rebuild, and a rule by hash edited, added or removed translates
//! again only the programs it applies to. Entries go through
//! `larp-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).
//!
//! The translator part of the key ([`build`]) is its epoch and revisions
//! where the check tool verified them for this build and this host's
//! settings (`larp_shader::emit::key`, `shader_manifest`), else its
//! sources ([`keyed_by`]); with the revisions some kept translations are
//! made again and compared ([`spot_check`]).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use larp_pipeline::{Cache, Converter};
use larp_shader::emit::key::Manifest;
use larp_shader::emit::{HostShader, MeshEmu, MeshOutput, StaticSampler, UserData};
use larp_shader::resource::RootIndexedView;
use larp_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
/// The cache's folder: where the stale mark goes ([`stale_mark`]).
static DIR: OnceLock<PathBuf> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
/// Where the pixel programs device removals were seen at are kept, beside the translations
/// (`larp_shader::emit::set_learned_no_live_quads`): one 16-digit hash a line.
const LEARNED_FILE: &str = "no-live-quads-learned.txt";
static LEARNED_PATH: OnceLock<PathBuf> = OnceLock::new();

pub fn use_shader_cache(dir: PathBuf) {
    let learned_path = dir.join(LEARNED_FILE);
    let learned: Vec<u64> = std::fs::read_to_string(&learned_path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| u64::from_str_radix(l.trim(), 16).ok().filter(|_| l.trim().len() == 16))
        .collect();
    if !learned.is_empty() {
        tracing::info!(
            programs = %learned.iter().map(|h| format!("{h:016x}")).collect::<Vec<_>>().join(","),
            "shader translation: pixel programs an earlier run removed the device at leave at the kill (AMD, {LEARNED_FILE})"
        );
    }
    larp_shader::emit::set_learned_no_live_quads(learned);
    let _ = LEARNED_PATH.set(learned_path);
    match Cache::open(dir.clone()) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
            let _ = DIR.set(dir);
        }
        Err(e) => tracing::warn!(error = %e, "shader cache: cannot be opened, every shader is translated afresh"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// The translation settings this host runs with, as both keys take them
/// ([`build`]): the package version, the loop limit, the view heap's null
/// slot and the end of the title's slots there (the caller probes them
/// first), the wave forms, the BVH fences, the heap index forms, the
/// programs marked non-uniform, every `LARP_` switch a translation reads
/// (`larp_shader::SWITCHES`) and the clean-up passes.
fn host_values(hash: &mut blake3::Hasher) {
    hash.update(env!("CARGO_PKG_VERSION").as_bytes());
    hash.update(&larp_shader::emit::loop_limit().to_le_bytes());
    // So are the view heap's null slot (it differs by host GPU) and the
    // null slot that ends the title's slots there (it follows from the
    // host's own regions, `descriptor/host.rs`): a translation cached
    // with another clamp must not be served.
    hash.update(&larp_shader::emit::view_heap_limit().to_le_bytes());
    hash.update(&larp_shader::emit::view_title_limit().to_le_bytes());
    // And whether the host runs waves of 32 (wave64 programs are made
    // for them then), and whether AMD BVH atomic fences are active.
    hash.update(&[
        u8::from(larp_shader::emit::host_uses_wave32()),
        u8::from(larp_shader::emit::bvh_fences_enabled()),
        u8::from(larp_shader::emit::heap_first_lane()),
    ]);
    // And the widest waves the host runs: a host of 64-lane waves retries
    // with the 32-lane forms what does not translate for 64.
    hash.update(&larp_shader::emit::host_max_wave().to_le_bytes());
    hash.update(&[u8::from(larp_shader::emit::ps_keep_waterfall_enabled()), u8::from(larp_shader::emit::no_barycentrics()), u8::from(larp_shader::emit::mesh_emulation())]);
    // And the programs whose heap indices are marked non-uniform: their default list
    // depends on the host (RDNA 2), not only on LARP_HEAP_NONUNIFORM.
    for program in larp_shader::emit::heap_nonuniform_programs() {
        hash.update(&program.to_le_bytes());
    }
    // So are the switches a translation reads: without them here a
    // run with a translator switch set is served the translations an
    // earlier run of the same executable cached with the switch unset.
    for name in larp_shader::SWITCHES {
        hash.update(name.as_bytes());
        hash.update(b"=");
        if let Some(value) = std::env::var_os(name) {
            hash.update(value.as_encoded_bytes());
        }
        hash.update(&[0]);
    }
    // And which clean-up passes ran over the translated code.
    // And `LARP_NO_LIVE_QUADS` as it comes out on this host, an AMD card's default included
    // (the host device is made by now): nothing when it takes no program, so the keys of
    // other hosts stay as they were. The learned list is keyed per program (`cached`).
    if let Some(value) = larp_shader::emit::no_live_quads_key() {
        hash.update(b"LARP_NO_LIVE_QUADS=");
        hash.update(value.as_bytes());
        hash.update(&[0]);
    }
    hash.update(&larp_shader::emit::shader_opt().to_le_bytes());
}

/// The digest (hex) of this host's translation settings ([`host_values`]):
/// a profile of the check tool with the same verified the translator's
/// epoch and revisions for them (`larp_shader::emit::key`).
pub(crate) fn host_signature() -> String {
    let mut hash = blake3::Hasher::new();
    host_values(&mut hash);
    hash.finalize().to_hex().to_string()
}

/// What the key stands for the translator's code by ([`build`]).
#[derive(Debug, PartialEq, Eq)]
enum Keyed {
    /// The epoch and the revisions in effect (`larp_shader::emit::key`),
    /// verified by the check tool for the profile named.
    Revisions { profile: String },
    /// The translator's sources and this file's code, and why not by the
    /// revisions.
    Sources { why: &'static str },
}

/// Whether the key may stand for the translator's code by its epoch and
/// revisions: only where the manifest `m` is for these very sources
/// (`sources`, `cache_source`), names this host's settings (`signature`)
/// among its profiles with this build's `revisions` there, and no kept
/// translation was found to differ from this translator's (`stale`).
/// Anywhere else by the sources, as before the manifest: a change the check
/// tool did not verify translates everything again, never serves an old
/// translation.
fn keyed_by(m: &Manifest, sources: &str, cache_source: &str, signature: &str, revisions: &str, stale: bool) -> Keyed {
    if m.sources != sources {
        return Keyed::Sources { why: "the manifest is for other sources (the check tool did not verify this build)" };
    }
    if m.cache_source != cache_source {
        return Keyed::Sources { why: "the manifest is for another shader_cache.rs (the entries' encoding)" };
    }
    let Some(profile) = m.profiles.iter().find(|p| p.signature == signature) else {
        return Keyed::Sources { why: "this host's translation settings are none of the manifest's profiles" };
    };
    if profile.revisions != revisions {
        return Keyed::Sources { why: "the manifest's revisions for these settings are not this build's" };
    }
    if stale {
        return Keyed::Sources { why: "a kept translation differed from this translator's (the stale mark in the cache)" };
    }
    Keyed::Revisions { profile: profile.name.clone() }
}

/// Whether the key stands for the translator's code by its revisions
/// ([`build`]): kept translations are then checked now and then
/// ([`spot_check`]).
static BY_REVISIONS: AtomicBool = AtomicBool::new(false);

/// The mark a kept translation that differed from this translator's
/// leaves for the key by revisions `key` ([`spot_check`]): with it the next
/// start keys on the sources ([`keyed_by`]).
fn stale_mark(key: &[u8; 32]) -> Option<PathBuf> {
    let hex = blake3::Hash::from_bytes(*key).to_hex();
    Some(DIR.get()?.join(format!("stale-translations-{}.txt", &hex[..16])))
}

/// The key by revisions ([`build`]), for the stale mark.
static REVISIONS_KEY: OnceLock<[u8; 32]> = OnceLock::new();

/// What identifies this translator: the translation settings it runs with
/// ([`host_values`]) and either its epoch and revisions, verified by the
/// check tool for these settings, or its sources (`larp_shader::SOURCES`,
/// their code without comments, doc comments and tests: the rules by hash
/// are not among them, each program's key takes its own, [`cached`]) with
/// this file's code likewise (the entries' encoding,
/// `LARP_SHADER_CACHE_SOURCE` from `build.rs`): [`keyed_by`].
fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        let limit = larp_shader::emit::loop_limit();
        if limit != larp_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::info!(
                limit,
                "LARP_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        crate::descriptor::host::probe_view_limit();
        let revisions = larp_shader::emit::key::revisions_digest();
        let by_revisions = {
            let mut hash = blake3::Hasher::new();
            hash.update(b"translator by revisions\0");
            hash.update(revisions.as_bytes());
            host_values(&mut hash);
            *hash.finalize().as_bytes()
        };
        let by_sources = {
            let mut hash = blake3::Hasher::new();
            hash.update(b"translator by sources\0");
            for source in [larp_shader::SOURCES, env!("LARP_SHADER_CACHE_SOURCE")] {
                hash.update(&(source.len() as u64).to_le_bytes());
                hash.update(source.as_bytes());
            }
            host_values(&mut hash);
            *hash.finalize().as_bytes()
        };
        let _ = REVISIONS_KEY.set(by_revisions);
        let stale = stale_mark(&by_revisions).is_some_and(|p| p.exists());
        let keyed = keyed_by(
            larp_shader::emit::key::manifest(),
            larp_shader::SOURCES,
            env!("LARP_SHADER_CACHE_SOURCE"),
            &host_signature(),
            &revisions,
            stale,
        );
        match keyed {
            Keyed::Revisions { profile } => {
                BY_REVISIONS.store(true, Ordering::Relaxed);
                tracing::info!(
                    profile,
                    epoch = larp_shader::emit::key::EPOCH,
                    revisions = ?larp_shader::emit::key::active(),
                    "shader cache: keyed by the translator's epoch and revisions, which the check tool verified for \
                     these settings: a change to its code translates again only where it changes what is made"
                );
                by_revisions
            }
            Keyed::Sources { why } => {
                tracing::info!(
                    why,
                    "shader cache: keyed by the translator's sources: a change to its code translates every shader again"
                );
                by_sources
            }
        }
    })
}

/// Adds the pixel programs of the commands lists stopped at in a device removal
/// (`host::in_flight`) to the learned list, for the next start; says which are new. Only
/// on AMD, where the safer form is what helps (0x887A0006 on entering the world).
pub(crate) fn learn_from_removal(programs: &[u64]) {
    if programs.is_empty() || !larp_shader::emit::host_is_amd_now() {
        return;
    }
    let Some(path) = LEARNED_PATH.get() else { return };
    let known: Vec<u64> = std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| u64::from_str_radix(l.trim(), 16).ok())
        .collect();
    let mut new = Vec::new();
    for &h in programs {
        if !known.contains(&h) && !new.contains(&h) {
            new.push(h);
        }
    }
    if new.is_empty() {
        return;
    }
    let text: String = new.iter().map(|h| format!("{h:016x}
")).collect();
    let written = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut f| std::io::Write::write_all(&mut f, text.as_bytes()));
    let names = new.iter().map(|h| format!("{h:016x}")).collect::<Vec<_>>().join(",");
    match written {
        Ok(()) => tracing::error!(
            programs = %names,
            "device removal: the pixel programs of the stopped commands are noted; the next start translates them in the safer form ({LEARNED_FILE})"
        ),
        Err(e) => tracing::warn!(programs = %names, "device removal: the pixel programs could not be noted: {e}"),
    }
}



/// Kept translations checked against this translator in a run ([`spot_check`]).
const SPOT_CHECKS: u64 = 16;

/// Whether the cache's `hit`-th hit (from 1) is one to check: the 10th,
/// then every 1,000th, up to [`SPOT_CHECKS`].
fn spot_check_due(hit: u64) -> bool {
    hit >= 10 && (hit - 10) % 1000 == 0 && (hit - 10) / 1000 < SPOT_CHECKS
}

/// A kept translation to check: which converter made it, its container,
/// and the entry as it was read.
struct SpotCheck {
    id: &'static str,
    container: Vec<u8>,
    kept: Vec<u8>,
}

/// With the key by revisions ([`build`]), now and then a kept translation
/// ([`spot_check_due`]) is made again on a thread of its own at the lowest
/// priority and compared with the entry. One that differs means the check
/// tool's verification missed what this host makes: a warning, and the
/// stale mark ([`stale_mark`]), with which the next start keys on the
/// sources and translates every shader again. The run goes on with what it
/// has (an old translation was served already).
fn spot_check(id: &'static str, container: &[u8], kept: &[u8]) {
    static QUEUE: Mutex<Option<std::sync::mpsc::Sender<SpotCheck>>> = Mutex::new(None);
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if queue.is_none() {
        let (send, receive) = std::sync::mpsc::channel::<SpotCheck>();
        let spawned = std::thread::Builder::new().name("larp-shader-check".into()).spawn(move || {
            // SAFETY: a plain call on our own thread.
            unsafe {
                use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST};
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
            }
            let [mut checked, mut differing] = [0u64; 2];
            for job in receive {
                let made = match job.id {
                    "shader-quad-mask.dxil" => larp_shader::emit::translate_quad_masked(&job.container),
                    _ => larp_shader::emit::translate(&job.container),
                };
                checked += 1;
                if made.map(|s| encode(&s)).ok().as_deref() != Some(&job.kept[..]) {
                    differing += 1;
                    let program = blake3::hash(&job.container).to_hex();
                    tracing::warn!(
                        program = &program[..16],
                        entry = job.id,
                        "shader cache: a kept translation differs from this translator's; the next start keys on the \
                         sources and translates every shader again"
                    );
                    if let Some(mark) = REVISIONS_KEY.get().and_then(stale_mark) {
                        let _ = std::fs::write(&mark, format!("program {} entry {}\n", &program[..16], job.id));
                    }
                }
                if checked == SPOT_CHECKS {
                    tracing::info!(checked, differing, "shader cache: kept translations checked against this translator");
                }
            }
        });
        match spawned {
            Ok(_) => *queue = Some(send),
            Err(e) => {
                tracing::warn!(error = %e, "shader cache: no thread to check kept translations");
                return;
            }
        }
    }
    if let Some(send) = queue.as_ref() {
        let _ = send.send(SpotCheck { id, container: container.to_vec(), kept: kept.to_vec() });
    }
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| larp_shader::emit::translate(c).map_err(|e| e.to_string());
    translation(container, "shader.dxil", translate)
}

/// The quad mask variant of a pixel program's translation
/// (`larp_shader::emit::translate_quad_masked`), from the cache when there
/// is one: an entry of its own, beside the program's translation.
pub(crate) fn host_shader_quad_masked(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| larp_shader::emit::translate_quad_masked(c).map_err(|e| e.to_string());
    translation(container, "shader-quad-mask.dxil", translate)
}

fn translation(
    container: &[u8],
    id: &'static str,
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    match CACHE.get() {
        Some(cache) => cached(
            cache,
            id,
            build(),
            larp_shader::emit::host_uses_wave32(),
            larp_shader::emit::differs_by_diagnostics(container),
            &larp_shader::emit::rules_for(container),
            container,
            translate,
        ),
        None => translate(container),
    }
}

/// The cache entry's converter: the build, host wave mode, diagnostics mark,
/// rules and container in ([`KEYED`] bytes before the container), the encoded
/// translation out. `ran` tells a miss from a hit.
struct Translate<F> {
    /// The converter's name: the translation or its quad mask variant.
    id: &'static str,
    translate: F,
    ran: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        self.id
    }
    fn version(&self) -> u32 {
        // Version 1 did not distinguish translations made for 32-lane hosts.
        2
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let shader = (self.translate)(&input[KEYED..]).map_err(anyhow::Error::msg)?;
        let _zone = larp_tracy::zone!("shader cache: encode");
        Ok(encode(&shader))
    }
}

/// The key's bytes before the container: the build, the host wave mode, the
/// diagnostics mark and the rules.
const KEYED: usize = 32 + 1 + 1 + 32 + 1;

/// `diagnostics`: whether this build's translation of the container is one a
/// build without the diagnostics feature does not make
/// (`larp_shader::emit::differs_by_diagnostics`). Only those entries are
/// kept apart: every other translation is the same in both builds, which
/// share them. `rules`: the digest of the rules by hash that apply to the
/// container's program (`larp_shader::emit::rules_for`).
fn cached(
    cache: &Cache,
    id: &'static str,
    build: &[u8; 32],
    wave32: bool,
    diagnostics: bool,
    rules: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    // And whether a device removal on this PC put the program on the learned list: keyed per
    // program, so a program learned later costs its own translation, not every one's.
    let learned = larp_shader::emit::learned_takes(container);
    let input = [&build[..], &[u8::from(wave32)], &[u8::from(diagnostics)], &rules[..], &[u8::from(learned)], container].concat();
    debug_assert_eq!(input.len(), KEYED + container.len());
    let converter = Translate {
        id,
        translate,
        ran: AtomicBool::new(false),
    };
    for _ in 0..2 {
        let path = cache
            .get_or_convert(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        let bytes = {
            let _zone = larp_tracy::zone!("shader cache: read");
            std::fs::read(&path).ok()
        };
        if let Some(shader) = bytes.as_deref().and_then(decode) {
            let ran = converter.ran.load(Ordering::Relaxed);
            let (counter, what) = if ran { (&MISSES, "translated and cached") } else { (&HITS, "from the cache") };
            let count = counter.fetch_add(1, Ordering::Relaxed) + 1;
            if !ran && BY_REVISIONS.load(Ordering::Relaxed) && spot_check_due(count) {
                spot_check(id, container, bytes.as_deref().unwrap_or_default());
            }
            tracing::trace!(path = %path.display(), "shader cache: {what}");
            return Ok(shader);
        }
        tracing::debug!(path = %path.display(), "shader cache: entry unreadable, translated again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(container)
}

const MAGIC: &[u8; 4] = b"VSH3";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// [`encode`], for the check tool (`shader_manifest`): what it compares is
/// what the cache keeps.
#[cfg(test)]
pub(crate) fn encode_for_check(s: &HostShader) -> Vec<u8> {
    encode(s)
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.half_views.len() as u32);
    for &(slot, dword) in &s.half_views {
        word(&mut out, u32::from(slot));
        word(&mut out, dword);
    }
    word(&mut out, s.half_accesses);
    for n in s.lds_meetings {
        word(&mut out, n);
    }
    word(&mut out, s.constant_reads.len() as u32);
    for &(slot, dword, end, computed) in &s.constant_reads {
        for value in [u32::from(slot), dword, end, computed] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.slot_views.len() as u32);
    for &(slot, entry) in &s.slot_views {
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
    }
    word(&mut out, u32::from(s.mesh_emu.is_some()));
    if let Some(m) = &s.mesh_emu {
        for v in [m.threads, m.max_vertices, m.max_primitives, m.vertex_dwords, m.prim_dwords, u32::from(m.reads_group_id)] {
            word(&mut out, v);
        }
        for outputs in [&m.vertex_outputs, &m.prim_outputs] {
            word(&mut out, outputs.len() as u32);
            for a in outputs {
                word(&mut out, a.name.len() as u32);
                out.extend(a.name.as_bytes());
                for v in [a.index, u32::from(a.kind), u32::from(a.comp), u32::from(a.interp), u32::from(a.row.is_some()), a.row.unwrap_or(0), u32::from(a.col), u32::from(a.cols), a.dword_offset] {
                    word(&mut out, v);
                }
            }
        }
    }
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let n = r.word()? as usize;
    let mut half_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        half_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let half_accesses = r.word()?;
    let lds_meetings = [r.word()?, r.word()?];
    let n = r.word()? as usize;
    let mut constant_reads = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        constant_reads.push((u8::try_from(r.word()?).ok()?, r.word()?, r.word()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut slot_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        slot_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    fn outputs(r: &mut Reader<'_>) -> Option<Vec<MeshOutput>> {
        let n = r.word()? as usize;
        if n > r.0.len() / 40 { return None; }
        let mut out = Vec::with_capacity(n.min(256));
        for _ in 0..n {
            let name = String::from_utf8(r.list()?).ok()?;
            let index = r.word()?;
            let kind = u8::try_from(r.word()?).ok()?;
            let comp = u8::try_from(r.word()?).ok()?;
            let interp = u8::try_from(r.word()?).ok()?;
            let present = r.word()?;
            let value = r.word()?;
            let row = match present { 0 => None, 1 => Some(value), _ => return None };
            let col = u8::try_from(r.word()?).ok()?;
            let cols = u8::try_from(r.word()?).ok()?;
            let dword_offset = r.word()?;
            out.push(MeshOutput { name, index, kind, comp, interp, row, col, cols, dword_offset });
        }
        Some(out)
    }
    let mesh_emu = match r.word()? {
        0 => None,
        1 => Some(MeshEmu {
            threads: r.word()?,
            max_vertices: r.word()?,
            max_primitives: r.word()?,
            vertex_dwords: r.word()?,
            prim_dwords: r.word()?,
            reads_group_id: match r.word()? { 0 => false, 1 => true, _ => return None },
            vertex_outputs: outputs(&mut r)?,
            prim_outputs: outputs(&mut r)?,
        }),
        _ => return None,
    };
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        half_views,
        half_accesses,
        lds_meetings,
        constant_reads,
        slot_views,
        mesh_emu,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_shader::emit::key::Profile;

    #[test]
    fn mesh_cache_roundtrip() {
        let mut shader = HostShader {
            stage: HwStage::Ps,
            dxil: vec![1, 2, 3],
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
            mesh_emu: None,
        };
        assert_eq!(decode(&encode(&shader)), Some(shader.clone()));
        let attr = MeshOutput {
            name: "SV_Position".into(), index: 0, kind: 3, comp: 9,
            interp: 4, row: Some(0), col: 0, cols: 4, dword_offset: 0,
        };
        shader.mesh_emu = Some(MeshEmu {
            threads: 64, max_vertices: 128, max_primitives: 64,
            vertex_dwords: 4, prim_dwords: 1, reads_group_id: true,
            vertex_outputs: vec![attr.clone()],
            prim_outputs: vec![MeshOutput { name: "PRIM".into(), row: None, cols: 1, ..attr }],
        });
        let bytes = encode(&shader);
        assert_eq!(decode(&bytes), Some(shader));
        for n in 0..bytes.len() {
            assert!(decode(&bytes[..n]).is_none(), "accepted truncated cache at {n}");
        }
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(decode(&trailing).is_none());
        let mut old = bytes;
        old[..4].copy_from_slice(b"VSH2");
        assert!(decode(&old).is_none());
    }

    fn manifest() -> Manifest {
        Manifest {
            sources: "src".into(),
            cache_source: "cache".into(),
            corpus: "corpus 1".into(),
            profiles: vec![Profile {
                name: "amd-wave64".into(),
                signature: "sig".into(),
                revisions: "rev".into(),
                outputs: "out".into(),
            }],
        }
    }

    #[test]
    fn keyed_by_revisions_only_where_the_manifest_verified_these_sources_and_settings() {
        let m = manifest();
        assert_eq!(keyed_by(&m, "src", "cache", "sig", "rev", false), Keyed::Revisions { profile: "amd-wave64".into() });
        // Anything else keys on the sources.
        for (sources, cache, sig, rev, stale) in [
            ("other", "cache", "sig", "rev", false),
            ("src", "other", "sig", "rev", false),
            ("src", "cache", "other", "rev", false),
            ("src", "cache", "sig", "other", false),
            ("src", "cache", "sig", "rev", true),
        ] {
            assert!(matches!(keyed_by(&m, sources, cache, sig, rev, stale), Keyed::Sources { .. }), "{sources} {cache} {sig} {rev} {stale}");
        }
        // An empty manifest verifies nothing.
        assert!(matches!(keyed_by(&Manifest::default(), "", "", "sig", "rev", false), Keyed::Sources { .. }));
    }

    #[test]
    fn spot_checks_are_the_10th_hit_then_every_1000th_up_to_16() {
        let due: Vec<u64> = (1..40_000).filter(|&n| spot_check_due(n)).collect();
        assert_eq!(due.len() as u64, SPOT_CHECKS);
        assert_eq!(due[..3], [10, 1010, 2010]);
        assert_eq!(*due.last().unwrap(), 15_010);
    }
}
