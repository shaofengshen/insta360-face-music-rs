//! Face-key + YOLO-presence playback authorization state machine.

use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use anyhow::{Result, anyhow, bail};

use crate::{
    shared::{DetectionSlot, MusicSlot, RecognitionSlot},
    types::{DetectionBatch, MusicState, MusicStatus, RecognitionBatch, ServiceState},
};

pub const DEFAULT_PLAYLIST_NAME: &str = "谢霆锋 - Viva";
pub const DEFAULT_ABSENCE_GRACE: f64 = 2.0;
pub const DEFAULT_SESSION_GRACE: f64 = 120.0;

#[derive(Debug, Clone)]
pub struct MusicConfig {
    pub playlist: String,
    pub confirm_hits: u32,
    pub absence_grace: Duration,
    pub session_grace: Duration,
    pub presence_stale_after: Duration,
    pub presence_confirm_batches: u32,
    pub playback_mismatch_polls: u32,
    pub playback_check_interval: Duration,
    pub command_timeout: Duration,
}

impl Default for MusicConfig {
    fn default() -> Self {
        Self {
            playlist: DEFAULT_PLAYLIST_NAME.into(),
            confirm_hits: 3,
            absence_grace: Duration::from_secs_f64(DEFAULT_ABSENCE_GRACE),
            session_grace: Duration::from_secs_f64(DEFAULT_SESSION_GRACE),
            presence_stale_after: Duration::from_secs_f64(5.0),
            presence_confirm_batches: 2,
            playback_mismatch_polls: 2,
            playback_check_interval: Duration::from_millis(500),
            command_timeout: Duration::from_secs(10),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MusicTrack {
    pub persistent_id: String,
    pub name: String,
    pub artist: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MusicPlayback {
    pub player_state: String,
    pub persistent_id: String,
    pub name: String,
}

pub trait MusicBackend: Send + Sync {
    fn play_random_track(
        &self,
        playlist_name: &str,
        excluded_persistent_id: &str,
    ) -> Result<MusicTrack>;
    fn playback_state(&self) -> Result<MusicPlayback>;
    fn playlist_contains_track(&self, playlist_name: &str, persistent_id: &str) -> Result<bool>;
    fn pause_if_playing(&self, persistent_id: &str) -> Result<bool>;
    fn resume_if_paused(&self, persistent_id: &str) -> Result<bool>;
}

const STATUS_SCRIPT: &str = r#"
with timeout of 10 seconds
    tell application "Music"
        set stateText to (player state as text)
        set trackID to ""
        set trackName to ""
        try
            set trackID to (persistent ID of current track as text)
            set trackName to (name of current track as text)
        end try
        return stateText & linefeed & trackID & linefeed & trackName
    end tell
end timeout
"#;

/// In-process AppleScript bridge. `NSAppleScript` sends Apple Events directly
/// and the hot playback-state query is compiled once. No `osascript` child is
/// forked for polling.
pub struct AppleMusicClient {
    timeout_secs: u64,
    status_script: Mutex<Option<objc2::rc::Retained<objc2_foundation::NSAppleScript>>>,
}

// `NSAppleScript` is not annotated Send/Sync by Apple's SDK. The application
// creates one client on the playback worker and the mutex serializes access to
// its lazily compiled script. The script is never touched by the render thread.
unsafe impl Send for AppleMusicClient {}
unsafe impl Sync for AppleMusicClient {}

impl AppleMusicClient {
    pub fn new(timeout: Duration) -> Self {
        Self {
            timeout_secs: timeout.as_secs().max(1),
            status_script: Mutex::new(None),
        }
    }

    fn status_script(&self) -> Result<objc2::rc::Retained<objc2_foundation::NSAppleScript>> {
        use objc2::AnyThread;
        use objc2_foundation::{NSAppleScript, NSString};
        let mut guard = self.status_script.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(script) = guard.as_ref() {
            return Ok(script.clone());
        }
        let source = NSString::from_str(STATUS_SCRIPT);
        let script = NSAppleScript::initWithSource(NSAppleScript::alloc(), &source)
            .ok_or_else(|| anyhow!("无法编译 Apple Music 状态脚本"))?;
        let mut error = None;
        // NSAppleScript compiles lazily on some systems. A harmless property
        // access forces the compiler and avoids paying it in a poll loop.
        if !script.isCompiled() {
            let compiled = unsafe { script.compileAndReturnError(Some(&mut error)) };
            if !compiled {
                return Err(anyhow!(format_script_error(error.as_deref())));
            }
        }
        let retained = script.clone();
        *guard = Some(script);
        Ok(retained)
    }

    fn execute_source(&self, source: &str) -> Result<String> {
        use objc2::AnyThread;
        use objc2::rc::Retained;
        use objc2_foundation::{NSAppleScript, NSString};
        let ns_source = NSString::from_str(source);
        let script = NSAppleScript::initWithSource(NSAppleScript::alloc(), &ns_source)
            .ok_or_else(|| anyhow!("无法创建 AppleScript"))?;
        let mut error: Option<
            Retained<
                objc2_foundation::NSDictionary<
                    objc2_foundation::NSString,
                    objc2::runtime::AnyObject,
                >,
            >,
        > = None;
        let result = unsafe { script.executeAndReturnError(Some(&mut error)) };
        if let Some(dict) = error.as_deref() {
            return Err(anyhow!(friendly_script_error(dict)));
        }
        Ok(result
            .stringValue()
            .map(|value| value.to_string())
            .unwrap_or_default())
    }

    fn execute_status(&self) -> Result<String> {
        use objc2::rc::Retained;
        use objc2_foundation::{NSDictionary, NSString};
        let script = self.status_script()?;
        let mut error: Option<Retained<NSDictionary<NSString, objc2::runtime::AnyObject>>> = None;
        let result = unsafe { script.executeAndReturnError(Some(&mut error)) };
        if let Some(dict) = error.as_deref() {
            return Err(anyhow!(friendly_script_error(dict)));
        }
        Ok(result
            .stringValue()
            .map(|value| value.to_string())
            .unwrap_or_default())
    }

    fn play_source(&self, playlist: &str, excluded: &str) -> String {
        let timeout = self.timeout_secs;
        let playlist = apple_string_literal(playlist);
        let excluded = apple_string_literal(excluded);
        format!(
            r#"
with timeout of {timeout} seconds
    set wantedPlaylist to "{playlist}"
    set excludedID to "{excluded}"
    tell application "Music"
        set targetPlaylist to missing value
        repeat with aPlaylist in user playlists
            if (name of aPlaylist as text) is wantedPlaylist then
                set targetPlaylist to contents of aPlaylist
                exit repeat
            end if
        end repeat
        if targetPlaylist is missing value then
            error "找不到 Apple Music 歌单：" & wantedPlaylist number -2700
        end if
        set candidates to {{}}
        repeat with aTrack in tracks of targetPlaylist
            try
                if enabled of aTrack is true then
                    set candidateID to (persistent ID of aTrack as text)
                    if excludedID is "" or candidateID is not excludedID then set end of candidates to contents of aTrack
                end if
            end try
        end repeat
        set candidateCount to count of candidates
        if candidateCount is 0 then
            if excludedID is "" then
                error "Apple Music 歌单没有可播放的曲目：" & wantedPlaylist number -2700
            else
                error "Apple Music 歌单没有除暂停曲目外的其他可播放曲目：" & wantedPlaylist number -2700
            end if
        end if
        set chosenTrack to item (random number from 1 to candidateCount) of candidates
        play chosenTrack once true
        set trackID to (persistent ID of chosenTrack as text)
        set trackName to (name of chosenTrack as text)
        set trackArtist to (artist of chosenTrack as text)
        return trackID & linefeed & trackName & linefeed & trackArtist
    end tell
end timeout
"#
        )
    }

    fn pause_source(&self, persistent_id: &str) -> String {
        let timeout = self.timeout_secs;
        let id = apple_string_literal(persistent_id);
        format!(
            r#"
with timeout of {timeout} seconds
    set wantedID to "{id}"
    tell application "Music"
        if player state is playing then
            try
                if (persistent ID of current track as text) is wantedID then
                    pause
                    return "paused"
                end if
            end try
        end if
        return "not-paused"
    end tell
end timeout
"#
        )
    }

    fn resume_source(&self, persistent_id: &str) -> String {
        let timeout = self.timeout_secs;
        let id = apple_string_literal(persistent_id);
        format!(
            r#"
with timeout of {timeout} seconds
    set wantedID to "{id}"
    tell application "Music"
        if player state is paused then
            try
                if (persistent ID of current track as text) is wantedID then
                    play
                    return "resumed"
                end if
            end try
        end if
        return "not-resumed"
    end tell
end timeout
"#
        )
    }

    fn playlist_membership_source(&self, playlist: &str, persistent_id: &str) -> String {
        let timeout = self.timeout_secs;
        let playlist = apple_string_literal(playlist);
        let id = apple_string_literal(persistent_id);
        format!(
            r#"
with timeout of {timeout} seconds
    set wantedPlaylist to "{playlist}"
    set wantedID to "{id}"
    tell application "Music"
        try
            if (count of (tracks of user playlist wantedPlaylist whose persistent ID is wantedID)) > 0 then
                return "yes"
            end if
        end try
        return "no"
    end tell
end timeout
"#
        )
    }
}

fn apple_string_literal(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
        .replace('\t', "\\t")
}

fn friendly_script_error(
    error: &objc2_foundation::NSDictionary<objc2_foundation::NSString, objc2::runtime::AnyObject>,
) -> String {
    use objc2_foundation::{NSAppleScriptErrorMessage, NSNumber, NSString};
    let message = error
        .objectForKey(unsafe { NSAppleScriptErrorMessage })
        .and_then(|value| value.downcast::<NSString>().ok())
        .map(|value| value.to_string())
        .unwrap_or_else(|| format!("{error:?}"));
    let number = error
        .objectForKey(unsafe { objc2_foundation::NSAppleScriptErrorNumber })
        .and_then(|value| value.downcast::<NSNumber>().ok())
        .map(|value| value.intValue());
    let normalized = message.split_whitespace().collect::<Vec<_>>().join(" ");
    if number == Some(-1743)
        || normalized.contains("-1743")
        || normalized.to_lowercase().contains("not authorized")
        || normalized.contains("未授权")
        || normalized.contains("不允许")
    {
        "未获授权控制 Apple Music；请在“系统设置 → 隐私与安全性 → 自动化”中允许当前应用控制 Music"
            .into()
    } else if normalized.is_empty() {
        number
            .map(|value| format!("AppleScript 错误 {value}"))
            .unwrap_or_else(|| "AppleScript 没有返回错误信息".into())
    } else {
        normalized.chars().take(180).collect()
    }
}

fn format_script_error(
    error: Option<
        &objc2_foundation::NSDictionary<objc2_foundation::NSString, objc2::runtime::AnyObject>,
    >,
) -> String {
    error
        .map(friendly_script_error)
        .unwrap_or_else(|| "无法编译 AppleScript".into())
}

impl MusicBackend for AppleMusicClient {
    fn play_random_track(
        &self,
        playlist_name: &str,
        excluded_persistent_id: &str,
    ) -> Result<MusicTrack> {
        let output =
            self.execute_source(&self.play_source(playlist_name, excluded_persistent_id))?;
        let fields: Vec<&str> = output.lines().collect();
        if fields.len() < 2 || fields[0].trim().is_empty() || fields[1].trim().is_empty() {
            bail!("Apple Music 返回了无法识别的播放结果");
        }
        Ok(MusicTrack {
            persistent_id: fields[0].trim().into(),
            name: fields[1].trim().into(),
            artist: fields.get(2).map_or("", |v| v.trim()).into(),
        })
    }

    fn playback_state(&self) -> Result<MusicPlayback> {
        let output = self.execute_status()?;
        let fields: Vec<&str> = output.lines().collect();
        if fields.is_empty() || fields[0].trim().is_empty() {
            bail!("Apple Music 返回了无法识别的播放状态");
        }
        Ok(MusicPlayback {
            player_state: fields[0].trim().to_lowercase(),
            persistent_id: fields.get(1).map_or("", |v| v.trim()).into(),
            name: fields.get(2).map_or("", |v| v.trim()).into(),
        })
    }

    fn playlist_contains_track(&self, playlist_name: &str, persistent_id: &str) -> Result<bool> {
        let source = self.playlist_membership_source(playlist_name, persistent_id);
        Ok(self.execute_source(&source)?.trim() == "yes")
    }

    fn pause_if_playing(&self, persistent_id: &str) -> Result<bool> {
        Ok(self
            .execute_source(&self.pause_source(persistent_id))?
            .trim()
            == "paused")
    }

    fn resume_if_paused(&self, persistent_id: &str) -> Result<bool> {
        Ok(self
            .execute_source(&self.resume_source(persistent_id))?
            .trim()
            == "resumed")
    }
}

pub trait RecognitionSource: Send + Sync {
    fn latest_batch(&self) -> Option<RecognitionBatch>;
    fn is_running(&self) -> bool;
    fn set_enabled(&self, _enabled: bool) {}
}

impl RecognitionSource for RecognitionSlot {
    fn latest_batch(&self) -> Option<RecognitionBatch> {
        self.batch.get()
    }
    fn is_running(&self) -> bool {
        self.status().state == ServiceState::Running
    }
    fn set_enabled(&self, enabled: bool) {
        RecognitionSlot::set_enabled(self, enabled);
    }
}

pub trait PresenceSource: Send + Sync {
    fn latest_batch(&self) -> Option<DetectionBatch>;
    fn is_running(&self) -> bool;
}

impl PresenceSource for DetectionSlot {
    fn latest_batch(&self) -> Option<DetectionBatch> {
        self.batch.get()
    }
    fn is_running(&self) -> bool {
        self.status().state == ServiceState::Running
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Waiting,
    Starting,
    Playing,
    Stopping,
    Grace,
    Resuming,
    Finished,
}

pub struct MusicService {
    stop: Arc<AtomicBool>,
    wake: Arc<(Mutex<()>, Condvar)>,
    handle: Option<JoinHandle<()>>,
    slot: Arc<MusicSlot>,
}

impl MusicService {
    pub fn start(
        recognizer: Arc<dyn RecognitionSource>,
        detector: Arc<dyn PresenceSource>,
        backend: Arc<dyn MusicBackend>,
        config: MusicConfig,
        target_name: String,
        slot: Arc<MusicSlot>,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let wake = Arc::new((Mutex::new(()), Condvar::new()));
        let stop_thread = stop.clone();
        let wake_thread = wake.clone();
        let slot_thread = slot.clone();
        let handle = thread::Builder::new()
            .name("apple-music-playback".into())
            .spawn(move || {
                run_music(
                    recognizer,
                    detector,
                    backend,
                    config,
                    target_name,
                    slot_thread,
                    stop_thread,
                    wake_thread,
                )
            })
            .ok();
        Self {
            stop,
            wake,
            handle,
            slot,
        }
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let (lock, condition) = &*self.wake;
        {
            let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            condition.notify_all();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }

    pub fn status(&self) -> MusicStatus {
        self.slot.status()
    }
}

impl Drop for MusicService {
    fn drop(&mut self) {
        self.stop();
    }
}

fn waiting_status(config: &MusicConfig, target_name: &str, renewed: bool) -> MusicStatus {
    let detail = if renewed {
        format!(
            "已超过 {} 秒，需要重新识别 {} 才能播放",
            config.session_grace.as_secs_f64(),
            target_name
        )
    } else {
        format!("等待 {} 完成人脸识别", target_name)
    };
    MusicStatus {
        state: MusicState::Idle,
        track: String::new(),
        detail,
    }
}

fn presence_evidence(
    detector: &Arc<dyn PresenceSource>,
    config: &MusicConfig,
    now: Instant,
) -> (bool, Option<(u64, Instant)>) {
    let Some(batch) = detector.latest_batch() else {
        return (false, None);
    };
    if !detector.is_running()
        || now.saturating_duration_since(batch.completed_at) > config.presence_stale_after
    {
        return (false, None);
    }
    (
        batch.person_present(),
        Some((batch.frame_sequence, batch.completed_at)),
    )
}

/// A playlist track that is already playing can be controlled without calling
/// `play`, which would restart it from the beginning. Restricting this to the
/// configured playlist keeps unrelated Apple Music playback outside our control.
fn currently_playing_playlist_track(
    backend: &Arc<dyn MusicBackend>,
    playlist: &str,
) -> Option<MusicTrack> {
    let playback = backend.playback_state().ok()?;
    if playback.player_state != "playing" || playback.persistent_id.is_empty() {
        return None;
    }
    match backend.playlist_contains_track(playlist, &playback.persistent_id) {
        Ok(true) => Some(MusicTrack {
            persistent_id: playback.persistent_id,
            name: playback.name,
            artist: String::new(),
        }),
        Ok(false) => None,
        Err(error) => {
            tracing::debug!(%error, "unable to check whether the current track belongs to the playlist");
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_music(
    recognizer: Arc<dyn RecognitionSource>,
    detector: Arc<dyn PresenceSource>,
    backend: Arc<dyn MusicBackend>,
    config: MusicConfig,
    target_name: String,
    slot: Arc<MusicSlot>,
    stop: Arc<AtomicBool>,
    wake: Arc<(Mutex<()>, Condvar)>,
) {
    let mut last_recognition_key: Option<(u64, Instant)> = None;
    let mut matched_hits = 0u32;
    let mut phase = Phase::Waiting;
    let mut owned_track: Option<MusicTrack> = None;
    let mut excluded_track_id = String::new();
    let mut paused_by_service = false;
    let mut absence_started_at: Option<Instant> = None;
    let mut paused_at: Option<Instant> = None;
    let mut last_presence_key: Option<(u64, Instant)> = None;
    let mut positive_run = 0u32;
    let mut playback_mismatches = 0u32;
    let mut retry_after = Instant::now();
    let mut retry_delay = Duration::from_millis(500);
    let mut next_poll = Instant::now();
    let mut next_reclaim_check = Instant::now();
    let mut current_status = waiting_status(&config, &target_name, false);
    slot.set_status(current_status.clone());

    while !stop.load(Ordering::Acquire) {
        recognizer.set_enabled(phase == Phase::Waiting);
        let now = Instant::now();
        let (raw_person_present, presence_key) = presence_evidence(&detector, &config, now);
        if raw_person_present {
            if presence_key.is_some() && presence_key != last_presence_key {
                positive_run = (positive_run + 1).min(config.presence_confirm_batches);
            }
            last_presence_key = presence_key;
        } else {
            positive_run = 0;
            last_presence_key = None;
        }
        let confirming_absence =
            absence_started_at.is_some() && matches!(phase, Phase::Playing | Phase::Stopping);
        let confirmed_presence = positive_run >= config.presence_confirm_batches;
        let person_present = raw_person_present && (!confirming_absence || confirmed_presence);

        let recognition_batch = recognizer.latest_batch();
        if let Some(batch) = recognition_batch.as_ref() {
            let key = (batch.frame_sequence, batch.completed_at);
            if last_recognition_key != Some(key) {
                last_recognition_key = Some(key);
                if phase == Phase::Waiting {
                    if batch.target_present {
                        matched_hits = (matched_hits + 1).min(config.confirm_hits);
                    } else {
                        matched_hits = 0;
                    }
                }
            }
        }

        if phase == Phase::Waiting {
            let recognition_is_fresh = recognizer.is_running()
                && recognition_batch.as_ref().is_some_and(|batch| {
                    now.saturating_duration_since(batch.completed_at) <= config.presence_stale_after
                });
            if matched_hits >= config.confirm_hits && person_present && recognition_is_fresh {
                phase = Phase::Starting;
                recognizer.set_enabled(false);
                owned_track = None;
                paused_by_service = false;
                absence_started_at = None;
                paused_at = None;
                positive_run = config.presence_confirm_batches;
                playback_mismatches = 0;
                retry_after = now;
                retry_delay = Duration::from_millis(500);
                matched_hits = 0;
                current_status = MusicStatus {
                    state: MusicState::Starting,
                    track: String::new(),
                    detail: format!("已识别 {}，正在从歌单随机选择音乐", target_name),
                };
                slot.set_status(current_status.clone());
            }
        }

        if phase != Phase::Waiting {
            if person_present {
                absence_started_at = None;
                if phase == Phase::Stopping {
                    phase = Phase::Playing;
                    current_status = MusicStatus {
                        state: MusicState::Playing,
                        track: owned_track
                            .as_ref()
                            .map_or(String::new(), |t| t.name.clone()),
                        detail: String::new(),
                    };
                    slot.set_status(current_status.clone());
                } else if phase == Phase::Grace {
                    phase = Phase::Resuming;
                    retry_after = now;
                    retry_delay = Duration::from_millis(500);
                    current_status = MusicStatus {
                        state: MusicState::Resuming,
                        track: owned_track
                            .as_ref()
                            .map_or(String::new(), |t| t.name.clone()),
                        detail: "检测到有人，正在继续播放刚才暂停的歌曲".into(),
                    };
                    slot.set_status(current_status.clone());
                }
            } else {
                if absence_started_at.is_none() {
                    absence_started_at = Some(now);
                }
                let absence_elapsed = now.saturating_duration_since(absence_started_at.unwrap());
                if phase == Phase::Playing && absence_elapsed >= config.absence_grace {
                    phase = Phase::Stopping;
                    retry_after = now;
                    retry_delay = Duration::from_millis(500);
                    current_status = MusicStatus {
                        state: MusicState::Stopping,
                        track: owned_track
                            .as_ref()
                            .map_or(String::new(), |t| t.name.clone()),
                        detail: "YOLO 未检测到人，正在暂停音乐".into(),
                    };
                    slot.set_status(current_status.clone());
                }
            }

            if !person_present
                && matches!(phase, Phase::Starting | Phase::Finished)
                && absence_started_at.is_some_and(|started| {
                    now.saturating_duration_since(started) >= config.absence_grace
                })
                && paused_at.is_none()
            {
                paused_at = Some(absence_started_at.unwrap() + config.absence_grace);
            }

            if !person_present
                && paused_at
                    .is_some_and(|at| now.saturating_duration_since(at) >= config.session_grace)
                && (paused_by_service
                    || matches!(phase, Phase::Starting | Phase::Finished | Phase::Grace))
            {
                if owned_track.is_some() && paused_by_service {
                    excluded_track_id = owned_track.as_ref().unwrap().persistent_id.clone();
                } else if !(phase == Phase::Starting && !excluded_track_id.is_empty()) {
                    excluded_track_id.clear();
                }
                phase = Phase::Waiting;
                recognizer.set_enabled(true);
                owned_track = None;
                paused_by_service = false;
                absence_started_at = None;
                paused_at = None;
                matched_hits = 0;
                retry_after = now;
                retry_delay = Duration::from_millis(500);
                current_status = waiting_status(&config, &target_name, true);
                slot.set_status(current_status.clone());
            }
        }

        // `Finished` means Apple Music stopped or the track was handed back to
        // the user. Apple Music can still be playing afterwards (for example,
        // the user pressed play again). Reclaim a playing track from our
        // playlist so a later departure is still able to pause it.
        if phase == Phase::Finished && now >= next_reclaim_check {
            next_reclaim_check = now + config.playback_check_interval;
            if let Some(track) = currently_playing_playlist_track(&backend, &config.playlist) {
                tracing::info!(track = %track.name, "reclaimed Apple Music playback from the configured playlist");
                owned_track = Some(track.clone());
                paused_by_service = false;
                absence_started_at = None;
                paused_at = None;
                playback_mismatches = 0;
                next_poll = now + config.playback_check_interval;
                phase = Phase::Playing;
                current_status = MusicStatus {
                    state: MusicState::Playing,
                    track: track.name,
                    detail: String::new(),
                };
                slot.set_status(current_status.clone());
            }
        }

        if phase == Phase::Starting && person_present && now >= retry_after {
            let existing_track = currently_playing_playlist_track(&backend, &config.playlist);
            let adopted_existing = existing_track.is_some();
            let playback_result = match existing_track {
                Some(track) => Ok(track),
                None => backend.play_random_track(&config.playlist, &excluded_track_id),
            };
            match playback_result {
                Ok(track) => {
                    if adopted_existing {
                        tracing::info!(track = %track.name, "adopted already-playing Apple Music track after authorization");
                    }
                    owned_track = Some(track.clone());
                    excluded_track_id.clear();
                    paused_by_service = false;
                    paused_at = None;
                    absence_started_at = None;
                    positive_run = config.presence_confirm_batches;
                    playback_mismatches = 0;
                    retry_after = now;
                    retry_delay = Duration::from_millis(500);
                    next_poll = now + config.playback_check_interval;
                    phase = Phase::Playing;
                    current_status = MusicStatus {
                        state: MusicState::Playing,
                        track: track.name,
                        detail: String::new(),
                    };
                    slot.set_status(current_status.clone());
                }
                Err(error) => {
                    retry_after = now + retry_delay;
                    retry_delay = (retry_delay.mul_f32(1.5)).min(Duration::from_secs(2));
                    current_status = MusicStatus {
                        state: MusicState::Error,
                        track: String::new(),
                        detail: truncate(
                            &format!("无法从歌单“{}”随机播放：{error}", config.playlist),
                            180,
                        ),
                    };
                    slot.set_status(current_status.clone());
                }
            }
        } else if phase == Phase::Playing && owned_track.is_some() && now >= next_poll {
            next_poll = now + config.playback_check_interval;
            match backend.playback_state() {
                Err(error) => tracing::debug!(%error, "unable to read Apple Music playback state"),
                Ok(playback) => {
                    if playback.player_state == "playing" && !playback.persistent_id.is_empty() {
                        playback_mismatches = 0;
                        if playback.persistent_id != owned_track.as_ref().unwrap().persistent_id {
                            owned_track = Some(MusicTrack {
                                persistent_id: playback.persistent_id,
                                name: if playback.name.trim().is_empty() {
                                    playback.name
                                } else {
                                    playback.name.trim().to_string()
                                },
                                artist: String::new(),
                            });
                        }
                        let track_name = owned_track.as_ref().unwrap().name.clone();
                        if current_status.state != MusicState::Playing
                            || current_status.track != track_name
                        {
                            current_status = MusicStatus {
                                state: MusicState::Playing,
                                track: track_name,
                                detail: String::new(),
                            };
                            slot.set_status(current_status.clone());
                        }
                    } else {
                        playback_mismatches += 1;
                        if playback_mismatches >= config.playback_mismatch_polls {
                            let finished_name = owned_track.as_ref().unwrap().name.clone();
                            let finished_naturally = playback.player_state == "stopped";
                            owned_track = None;
                            paused_by_service = false;
                            paused_at = None;
                            phase = Phase::Finished;
                            current_status = MusicStatus {
                                state: MusicState::Finished,
                                track: finished_name,
                                detail: if finished_naturally {
                                    "音乐已播放完毕，等待画面无人后结束本轮授权"
                                } else {
                                    "播放已被暂停或切换，等待画面无人后结束本轮授权"
                                }
                                .into(),
                            };
                            slot.set_status(current_status.clone());
                        }
                    }
                }
            }
        } else if phase == Phase::Stopping
            && owned_track.is_some()
            && !person_present
            && now >= retry_after
        {
            match backend.pause_if_playing(&owned_track.as_ref().unwrap().persistent_id) {
                Err(error) => {
                    retry_after = now + retry_delay;
                    retry_delay = (retry_delay.mul_f32(1.5)).min(Duration::from_secs(2));
                    current_status = MusicStatus {
                        state: MusicState::Error,
                        track: owned_track.as_ref().unwrap().name.clone(),
                        detail: truncate(&format!("无法暂停 Apple Music：{error}"), 180),
                    };
                    slot.set_status(current_status.clone());
                }
                Ok(did_pause) => {
                    if did_pause {
                        paused_by_service = true;
                        if paused_at.is_none() {
                            paused_at = Some(now);
                        }
                        phase = Phase::Grace;
                        retry_after = now;
                        retry_delay = Duration::from_millis(500);
                        current_status = MusicStatus {
                            state: MusicState::Paused,
                            track: owned_track.as_ref().unwrap().name.clone(),
                            detail: format!(
                                "画面中无人；{} 秒内重新检测到任何人都会继续播放，超时后需重新识别 {}",
                                config.session_grace.as_secs_f64(),
                                target_name
                            ),
                        };
                        slot.set_status(current_status.clone());
                    } else {
                        match backend.playback_state() {
                            Err(error) => {
                                retry_after = now + retry_delay;
                                retry_delay =
                                    (retry_delay.mul_f32(1.5)).min(Duration::from_secs(2));
                                current_status = MusicStatus {
                                    state: MusicState::Error,
                                    track: owned_track.as_ref().unwrap().name.clone(),
                                    detail: truncate(
                                        &format!("无法确认 Apple Music 播放状态：{error}"),
                                        180,
                                    ),
                                };
                                slot.set_status(current_status.clone());
                            }
                            Ok(playback) => {
                                let switched = playback.player_state == "playing"
                                    && !playback.persistent_id.is_empty()
                                    && playback.persistent_id
                                        != owned_track.as_ref().unwrap().persistent_id;
                                if switched {
                                    owned_track = Some(MusicTrack {
                                        persistent_id: playback.persistent_id,
                                        name: if playback.name.trim().is_empty() {
                                            playback.name
                                        } else {
                                            playback.name.trim().to_string()
                                        },
                                        artist: String::new(),
                                    });
                                    retry_after = now;
                                    retry_delay = Duration::from_millis(500);
                                    current_status = MusicStatus {
                                        state: MusicState::Stopping,
                                        track: owned_track.as_ref().unwrap().name.clone(),
                                        detail: "播放曲目已切换，继续暂停当前歌曲".into(),
                                    };
                                    slot.set_status(current_status.clone());
                                } else if playback.player_state == "playing"
                                    && playback.persistent_id
                                        == owned_track.as_ref().unwrap().persistent_id
                                {
                                    retry_after = now + retry_delay;
                                    retry_delay =
                                        (retry_delay.mul_f32(1.5)).min(Duration::from_secs(2));
                                    current_status = MusicStatus {
                                        state: MusicState::Error,
                                        track: owned_track.as_ref().unwrap().name.clone(),
                                        detail: "Apple Music 尚未暂停，稍后重试".into(),
                                    };
                                    slot.set_status(current_status.clone());
                                } else {
                                    let finished_name = owned_track.as_ref().unwrap().name.clone();
                                    owned_track = None;
                                    paused_by_service = false;
                                    phase = Phase::Finished;
                                    paused_at.get_or_insert(now);
                                    retry_after = now;
                                    retry_delay = Duration::from_millis(500);
                                    current_status = MusicStatus {
                                        state: MusicState::Finished,
                                        track: finished_name,
                                        detail:
                                            "曲目已结束或已由用户控制，等待画面无人后结束本轮授权"
                                                .into(),
                                    };
                                    slot.set_status(current_status.clone());
                                }
                            }
                        }
                    }
                }
            }
        } else if phase == Phase::Resuming && owned_track.is_some() {
            if !person_present {
                match backend.playback_state() {
                    Err(error) => {
                        tracing::debug!(%error, "unable to verify playback after a return")
                    }
                    Ok(playback) => {
                        let same_id =
                            playback.persistent_id == owned_track.as_ref().unwrap().persistent_id;
                        if playback.player_state == "playing" && same_id {
                            phase = Phase::Stopping;
                            retry_after = now;
                        } else if playback.player_state == "paused" && same_id {
                            phase = Phase::Grace;
                        } else {
                            owned_track = None;
                            paused_by_service = false;
                            paused_at = None;
                            phase = Phase::Finished;
                        }
                    }
                }
            } else if now >= retry_after {
                let owned_id = owned_track.as_ref().unwrap().persistent_id.clone();
                let result = backend.resume_if_paused(&owned_id).and_then(|resumed| {
                    if resumed {
                        Ok((true, None))
                    } else {
                        Ok((false, Some(backend.playback_state()?)))
                    }
                });
                match result {
                    Err(error) => {
                        retry_after = now + retry_delay;
                        retry_delay = (retry_delay.mul_f32(1.5)).min(Duration::from_secs(2));
                        current_status = MusicStatus {
                            state: MusicState::Error,
                            track: owned_track.as_ref().unwrap().name.clone(),
                            detail: truncate(&format!("无法继续 Apple Music 曲目：{error}"), 180),
                        };
                        slot.set_status(current_status.clone());
                    }
                    Ok((resumed, playback)) => {
                        let playing_same = playback.as_ref().is_some_and(|state| {
                            state.player_state == "playing"
                                && state.persistent_id
                                    == owned_track.as_ref().unwrap().persistent_id
                        });
                        if resumed || playing_same {
                            paused_by_service = false;
                            paused_at = None;
                            positive_run = config.presence_confirm_batches;
                            playback_mismatches = 0;
                            retry_after = now;
                            retry_delay = Duration::from_millis(500);
                            next_poll = now + config.playback_check_interval;
                            phase = Phase::Playing;
                            current_status = MusicStatus {
                                state: MusicState::Playing,
                                track: owned_track.as_ref().unwrap().name.clone(),
                                detail: String::new(),
                            };
                            slot.set_status(current_status.clone());
                        } else {
                            let paused_same = playback.as_ref().is_some_and(|state| {
                                state.player_state == "paused"
                                    && state.persistent_id
                                        == owned_track.as_ref().unwrap().persistent_id
                            });
                            if paused_same {
                                retry_after = now + retry_delay;
                                retry_delay =
                                    (retry_delay.mul_f32(1.5)).min(Duration::from_secs(2));
                                current_status = MusicStatus {
                                    state: MusicState::Error,
                                    track: owned_track.as_ref().unwrap().name.clone(),
                                    detail: "Apple Music 尚未恢复播放，稍后重试".into(),
                                };
                                slot.set_status(current_status.clone());
                            } else {
                                let finished_name = owned_track.as_ref().unwrap().name.clone();
                                owned_track = None;
                                paused_by_service = false;
                                paused_at = None;
                                phase = Phase::Finished;
                                retry_after = now;
                                retry_delay = Duration::from_millis(500);
                                current_status = MusicStatus {
                                    state: MusicState::Finished,
                                    track: finished_name,
                                    detail: "播放已暂停或 Apple Music 已切换曲目，等待画面无人后结束本轮授权".into(),
                                };
                                slot.set_status(current_status.clone());
                            }
                        }
                    }
                }
            }
        }

        let guard = wake.0.lock().unwrap_or_else(|e| e.into_inner());
        let _ = wake.1.wait_timeout(guard, Duration::from_millis(10));
    }

    if let Some(track) = owned_track.as_ref() {
        if let Err(error) = backend.pause_if_playing(&track.persistent_id) {
            tracing::debug!(%error, "unable to pause Apple Music during shutdown");
        }
    }
}

fn truncate(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Detection, FaceObservation};
    use std::sync::RwLock;

    struct MutableRecognizer {
        batch: RwLock<Option<RecognitionBatch>>,
        enabled_history: Mutex<Vec<bool>>,
    }
    impl MutableRecognizer {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                batch: RwLock::new(None),
                enabled_history: Mutex::new(Vec::new()),
            })
        }
        fn set(&self, present: bool) {
            *self.batch.write().unwrap() = Some(RecognitionBatch {
                frame_sequence: 1,
                face_count: 0,
                faces: vec![FaceObservation {
                    bbox: [0.1, 0.1, 0.4, 0.8],
                    detection_score: 0.95,
                    similarity: Some(if present { 0.9 } else { 0.1 }),
                    matched: present,
                }],
                target_present: present,
                best_similarity: Some(if present { 0.9 } else { 0.1 }),
                inference_ms: 1.0,
                completed_at: Instant::now(),
            });
        }
    }
    impl RecognitionSource for MutableRecognizer {
        fn latest_batch(&self) -> Option<RecognitionBatch> {
            self.batch.read().unwrap().clone()
        }
        fn is_running(&self) -> bool {
            true
        }
        fn set_enabled(&self, enabled: bool) {
            let mut history = self.enabled_history.lock().unwrap();
            if history.last().copied() != Some(enabled) {
                history.push(enabled);
            }
        }
    }

    struct MutableDetector {
        batch: RwLock<Option<DetectionBatch>>,
        running: AtomicBool,
    }
    impl MutableDetector {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                batch: RwLock::new(None),
                running: AtomicBool::new(true),
            })
        }
        fn set_object(&self, label: &str, class_id: usize) {
            let sequence = self
                .batch
                .read()
                .unwrap()
                .as_ref()
                .map_or(0, |b| b.frame_sequence)
                + 1;
            *self.batch.write().unwrap() = Some(DetectionBatch {
                frame_sequence: sequence,
                detections: vec![Detection {
                    class_id,
                    label: label.into(),
                    confidence: 0.92,
                    bbox: [0.1, 0.1, 0.4, 0.9],
                }],
                inference_ms: 1.0,
                completed_at: Instant::now(),
            });
        }
        fn set_person(&self, present: bool) {
            if present {
                self.set_object("person", 0)
            } else {
                let sequence = self
                    .batch
                    .read()
                    .unwrap()
                    .as_ref()
                    .map_or(0, |b| b.frame_sequence)
                    + 1;
                *self.batch.write().unwrap() = Some(DetectionBatch {
                    frame_sequence: sequence,
                    detections: Vec::new(),
                    inference_ms: 1.0,
                    completed_at: Instant::now(),
                });
            }
        }
    }
    impl PresenceSource for MutableDetector {
        fn latest_batch(&self) -> Option<DetectionBatch> {
            self.batch.read().unwrap().clone()
        }
        fn is_running(&self) -> bool {
            self.running.load(Ordering::Acquire)
        }
    }

    #[derive(Default)]
    struct FakeBackend {
        state: Mutex<FakeState>,
    }
    #[derive(Default)]
    struct FakeState {
        played: Vec<String>,
        paused: Vec<String>,
        resumed: Vec<String>,
        excluded: Vec<String>,
        playlist_ids: Vec<String>,
        player_state: String,
        id: String,
        name: String,
        tracks: Vec<String>,
    }
    impl FakeBackend {
        fn with_tracks() -> Arc<Self> {
            Arc::new(Self {
                state: Mutex::new(FakeState {
                    tracks: vec!["第一首".into(), "第二首".into(), "第三首".into()],
                    playlist_ids: vec!["track-1".into(), "track-2".into(), "track-3".into()],
                    ..Default::default()
                }),
            })
        }
    }
    impl MusicBackend for FakeBackend {
        fn play_random_track(&self, _playlist: &str, excluded: &str) -> Result<MusicTrack> {
            let mut state = self.state.lock().unwrap();
            if !excluded.is_empty() && state.tracks.len() <= 1 {
                bail!("没有其他可播放曲目");
            }
            state.excluded.push(excluded.into());
            let name = state.tracks[state.played.len() % state.tracks.len()].clone();
            state.played.push(name.clone());
            state.id = format!("track-{}", state.played.len());
            state.name = name.clone();
            state.player_state = "playing".into();
            Ok(MusicTrack {
                persistent_id: state.id.clone(),
                name,
                artist: String::new(),
            })
        }
        fn playback_state(&self) -> Result<MusicPlayback> {
            let state = self.state.lock().unwrap();
            Ok(MusicPlayback {
                player_state: state.player_state.clone(),
                persistent_id: state.id.clone(),
                name: state.name.clone(),
            })
        }
        fn playlist_contains_track(&self, _playlist: &str, id: &str) -> Result<bool> {
            Ok(self
                .state
                .lock()
                .unwrap()
                .playlist_ids
                .iter()
                .any(|item| item == id))
        }
        fn pause_if_playing(&self, id: &str) -> Result<bool> {
            let mut state = self.state.lock().unwrap();
            if state.player_state == "playing" && state.id == id {
                state.player_state = "paused".into();
                state.paused.push(id.into());
                Ok(true)
            } else {
                Ok(false)
            }
        }
        fn resume_if_paused(&self, id: &str) -> Result<bool> {
            let mut state = self.state.lock().unwrap();
            if state.player_state == "paused" && state.id == id {
                state.player_state = "playing".into();
                state.resumed.push(id.into());
                Ok(true)
            } else {
                Ok(false)
            }
        }
    }

    fn wait_until(mut predicate: impl FnMut() -> bool, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if predicate() {
                return true;
            }
            thread::sleep(Duration::from_millis(5));
        }
        predicate()
    }

    fn start_playing() -> (
        Arc<MutableRecognizer>,
        Arc<MutableDetector>,
        Arc<FakeBackend>,
        MusicService,
        Arc<MusicSlot>,
    ) {
        let recognizer = MutableRecognizer::new();
        let detector = MutableDetector::new();
        detector.set_person(true);
        let backend = FakeBackend::with_tracks();
        let slot = MusicSlot::new();
        let config = MusicConfig {
            confirm_hits: 2,
            absence_grace: Duration::from_millis(80),
            session_grace: Duration::from_millis(300),
            presence_stale_after: Duration::from_secs(2),
            playback_check_interval: Duration::from_millis(30),
            ..Default::default()
        };
        let service = MusicService::start(
            recognizer.clone(),
            detector.clone(),
            backend.clone(),
            config,
            "shaofeng".into(),
            slot.clone(),
        );
        recognizer.set(true);
        thread::sleep(Duration::from_millis(30));
        recognizer.set(true);
        assert!(wait_until(
            || backend.state.lock().unwrap().played.len() == 1,
            Duration::from_secs(2)
        ));
        assert_eq!(
            *recognizer.enabled_history.lock().unwrap(),
            vec![true, false]
        );
        (recognizer, detector, backend, service, slot)
    }

    #[test]
    fn unmatched_faces_never_start_music() {
        let recognizer = MutableRecognizer::new();
        let detector = MutableDetector::new();
        detector.set_person(true);
        recognizer.set(false);
        let backend = FakeBackend::with_tracks();
        let slot = MusicSlot::new();
        let mut service = MusicService::start(
            recognizer,
            detector,
            backend.clone(),
            MusicConfig {
                confirm_hits: 2,
                absence_grace: Duration::from_millis(80),
                session_grace: Duration::from_millis(300),
                playback_check_interval: Duration::from_millis(30),
                ..Default::default()
            },
            "shaofeng".into(),
            slot.clone(),
        );
        thread::sleep(Duration::from_millis(140));
        assert!(backend.state.lock().unwrap().played.is_empty());
        assert_eq!(slot.status().state, MusicState::Idle);
        service.stop();
    }

    #[test]
    fn empty_scene_pauses_and_any_person_resumes_same_track() {
        let (recognizer, detector, backend, mut service, slot) = start_playing();
        detector.set_person(false);
        assert!(wait_until(
            || slot.status().state == MusicState::Paused,
            Duration::from_secs(2)
        ));
        assert_eq!(slot.status().state, MusicState::Paused);
        recognizer.set(false);
        detector.set_person(true);
        assert!(wait_until(
            || backend.state.lock().unwrap().resumed == vec!["track-1"],
            Duration::from_secs(2)
        ));
        assert_eq!(backend.state.lock().unwrap().played, vec!["第一首"]);
        assert_eq!(slot.status().state, MusicState::Playing);
        service.stop();
    }

    #[test]
    fn non_person_object_does_not_count_as_presence() {
        let (_recognizer, detector, _backend, mut service, slot) = start_playing();
        detector.set_object("car", 2);
        assert!(wait_until(
            || slot.status().state == MusicState::Paused,
            Duration::from_secs(2)
        ));
        assert_eq!(slot.status().state, MusicState::Paused);
        service.stop();
    }

    #[test]
    fn authorization_adopts_already_playing_playlist_track_then_pauses_on_departure() {
        let recognizer = MutableRecognizer::new();
        let detector = MutableDetector::new();
        detector.set_person(true);
        let backend = FakeBackend::with_tracks();
        {
            let mut state = backend.state.lock().unwrap();
            state.player_state = "playing".into();
            state.id = "track-2".into();
            state.name = "第二首".into();
        }
        let slot = MusicSlot::new();
        let mut service = MusicService::start(
            recognizer.clone(),
            detector.clone(),
            backend.clone(),
            MusicConfig {
                confirm_hits: 2,
                absence_grace: Duration::from_millis(80),
                session_grace: Duration::from_millis(300),
                playback_check_interval: Duration::from_millis(30),
                ..Default::default()
            },
            "shaofeng".into(),
            slot.clone(),
        );
        recognizer.set(true);
        thread::sleep(Duration::from_millis(30));
        recognizer.set(true);
        assert!(wait_until(
            || slot.status().state == MusicState::Playing,
            Duration::from_secs(2)
        ));
        assert_eq!(slot.status().track, "第二首");
        assert!(backend.state.lock().unwrap().played.is_empty());

        detector.set_person(false);
        assert!(wait_until(
            || slot.status().state == MusicState::Paused,
            Duration::from_secs(2)
        ));
        assert_eq!(backend.state.lock().unwrap().paused, vec!["track-2"]);
        service.stop();
    }

    #[test]
    fn finished_session_reclaims_playlist_track_that_starts_playing_again() {
        let (_recognizer, detector, backend, mut service, slot) = start_playing();
        backend.state.lock().unwrap().player_state = "paused".into();
        assert!(wait_until(
            || slot.status().state == MusicState::Finished,
            Duration::from_secs(2)
        ));

        {
            let mut state = backend.state.lock().unwrap();
            state.player_state = "playing".into();
        }
        assert!(wait_until(
            || slot.status().state == MusicState::Playing,
            Duration::from_secs(2)
        ));
        assert_eq!(backend.state.lock().unwrap().played.len(), 1);

        detector.set_person(false);
        assert!(wait_until(
            || slot.status().state == MusicState::Paused,
            Duration::from_secs(2)
        ));
        assert_eq!(backend.state.lock().unwrap().paused, vec!["track-1"]);
        service.stop();
    }

    #[test]
    fn playback_outside_configured_playlist_is_not_reclaimed() {
        let (_recognizer, _detector, backend, mut service, slot) = start_playing();
        backend.state.lock().unwrap().player_state = "paused".into();
        assert!(wait_until(
            || slot.status().state == MusicState::Finished,
            Duration::from_secs(2)
        ));

        {
            let mut state = backend.state.lock().unwrap();
            state.player_state = "playing".into();
            state.id = "unrelated-track".into();
            state.name = "其他音乐".into();
        }
        thread::sleep(Duration::from_millis(120));
        assert_eq!(slot.status().state, MusicState::Finished);
        assert!(backend.state.lock().unwrap().paused.is_empty());
        service.stop();
    }

    #[test]
    fn expiry_requires_face_and_excludes_paused_track() {
        let (recognizer, detector, backend, mut service, slot) = start_playing();
        detector.set_person(false);
        assert!(wait_until(
            || backend.state.lock().unwrap().paused.len() == 1,
            Duration::from_secs(2)
        ));
        assert!(wait_until(
            || slot.status().state == MusicState::Idle,
            Duration::from_secs(2)
        ));
        let played_before = backend.state.lock().unwrap().played.len();
        detector.set_person(true);
        thread::sleep(Duration::from_millis(120));
        assert_eq!(backend.state.lock().unwrap().played.len(), played_before);
        recognizer.set(true);
        thread::sleep(Duration::from_millis(30));
        recognizer.set(true);
        assert!(wait_until(
            || backend.state.lock().unwrap().played.len() > played_before,
            Duration::from_secs(2)
        ));
        assert_eq!(
            backend.state.lock().unwrap().played.last().unwrap(),
            "第二首"
        );
        assert_eq!(
            backend.state.lock().unwrap().excluded.last().unwrap(),
            "track-1"
        );
        assert_eq!(
            *recognizer.enabled_history.lock().unwrap(),
            vec![true, false, true, false]
        );
        service.stop();
    }

    #[test]
    fn apple_string_literal_escapes_quotes_and_newlines() {
        assert_eq!(apple_string_literal("a\"b\nc\\d"), "a\\\"b\\nc\\\\d");
    }
}
