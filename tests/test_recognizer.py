"""recognizer.py checks with stand-ins for NVDA modules: repeated presses, cancel, a stuck recognition,
auto refresh, the missing Visual C++ runtime and the library log.

Run: .venv/Scripts/python -m pytest tests/test_recognizer.py
"""

import ctypes
import importlib
import sys
import threading
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PLUGIN = ROOT / "addon" / "globalPlugins" / "paddleOcr"
# A package name of its own: the real paddleOcr/__init__.py needs wx and NVDA's GUI.
PKG = "paddleOcrUnderTest"
WAIT = 5

# Everything the stand-ins do, in order: ("say", text), ("result", value), ("recognize", None).
events = []


def _say(text):
	events.append(("say", text))


def _module(name, **attrs):
	module = types.ModuleType(name)
	module.__dict__.update(attrs)
	return module


class _Log:
	def __init__(self):
		self.warnings = []

	def debug(self, msg, *args, **kwargs):
		pass

	def error(self, msg, *args, **kwargs):
		pass

	def exception(self, msg, *args, **kwargs):
		pass

	def warning(self, msg, *args, **kwargs):
		self.warnings.append(msg)


class _ResultObject:
	"""Stand-in for recogUi.RecogResultNVDAObject."""


class _RecogUi:
	"""The parts of NVDA 2026.3 contentRecog.recogUi.recognizeNavigatorObject that matter here."""

	def __init__(self):
		self.active = None
		self.visible = True
		self.done = threading.Event()

	def recognizeNavigatorObject(self, recognizer):
		if isinstance(api.focus, _ResultObject):
			_say("Already in a content recognition result")
			return
		if not self.visible:
			_say("Content is not visible")
			return
		if self.active:
			self.active.cancel()
		_say("Recognizing")
		# What NVDA captures: the location of the navigator object at this moment.
		events.append(("navigator", api.navigator))
		self.active = recognizer
		recognizer.recognize(_pixels(), _imageInfo(), self.onFirstResult)

	def onFirstResult(self, result):
		self.active = None
		events.append(("result", result))
		self.done.set()


def _pixels():
	return (ctypes.c_ubyte * (4 * 3 * 4))()


def _imageInfo():
	# The capture is at the top left corner of the screen, so its pixels are screen pixels.
	same = lambda value: value  # noqa: E731
	return types.SimpleNamespace(
		recogWidth=4,
		recogHeight=3,
		convertXToScreen=same,
		convertYToScreen=same,
		convertWidthToScreen=same,
		convertHeightToScreen=same,
	)


# What the fake engine reads: one line of one word.
LINE = [{"x": 1, "y": 1, "width": 2, "height": 1, "text": "line"}]


class _FakeEngine:
	"""Stand-in for engine.py: recognition waits until the test opens the gate."""

	gate = threading.Event()
	latinOnly, eastSlavicOnly, anyCyrillic = "latinOnly", "eastSlavicOnly", "anyCyrillic"
	# The allowed= of every engine built, in order.
	built = []  # noqa: RUF012

	@staticmethod
	def bgraToBgr(buf, w, h):
		return buf

	@staticmethod
	def rgbToBgr(rgb, alpha, w, h):
		return rgb

	class OcrEngine:
		def __init__(self, *args, allowed=None, **kwargs):
			_FakeEngine.built.append(allowed)

		def recognize(self, bgr, takeOwnership=False):
			assert takeOwnership is True
			assert _FakeEngine.gate.wait(WAIT)
			return [LINE]


class _Rect:
	"""Stand-in for locationHelper.RectLTRB."""

	def __init__(self, left, top, right, bottom):
		self.left, self.top, self.right, self.bottom = left, top, right, bottom

	@property
	def center(self):
		x, y = round((self.left + self.right) / 2), round((self.top + self.bottom) / 2)
		return types.SimpleNamespace(x=x, y=y)

	def __eq__(self, other):
		return vars(self) == vars(other)


class _LinesWordsResult:
	"""NVDA 2026.3 contentRecog.LinesWordsResult: words with their start offsets, a space between them."""

	def __init__(self, data, imageInfo):
		self.data = data
		self.words = []
		offset = 0
		for line in data:
			for i, word in enumerate(line):
				offset += i > 0
				box = {"left": word["x"], "top": word["y"], "width": word["width"], "height": word["height"]}
				self.words.append(types.SimpleNamespace(offset=offset, **box))
				offset += len(word["text"])
			offset += 1


class _LwrTextInfo:
	"""NVDA 2026.3 LwrTextInfo: the rect of an offset is its word's rect; a point is the rect's middle."""

	def __init__(self, obj, position, result):
		self.obj, self.result = obj, result
		self._startOffset = position
		self.bookmark = types.SimpleNamespace(startOffset=position)

	def _getPointFromOffset(self, offset):
		return self._getBoundingRectFromOffset(offset).center

	def _getBoundingRectFromOffset(self, offset):
		word = None
		for nextWord in self.result.words:
			if nextWord.offset > offset:
				break
			word = nextWord
		return _Rect(word.left, word.top, word.left + word.width, word.top + word.height)


# Stand-ins for the mouse: clicks and cursor moves in order, and callLater calls run by the test.
mouse = []
later = []
_cursor = [500, 600]


def _setCursorPos(x, y):
	_cursor[:] = [x, y]
	mouse.append(("move", x, y))


nvdaLanguage = "en"
api = _module("api", focus=None)
api.getFocusObject = lambda: api.focus
# The navigator, the review cursor and the review mode as NVDA keeps them.
globalVars = _module("globalVars", reviewPosition=None)
review = _module("review", mode="object")
review.getCurrentMode = lambda: review.mode
review.setCurrentMode = lambda mode, updateReviewPosition=True: setattr(review, "mode", mode)
api.getNavigatorObject = lambda: api.navigator


def _setNavigatorObject(obj, isFocus=False):
	# Like NVDA: the review cursor is forgotten, and document review may switch to object review.
	api.navigator = obj
	globalVars.reviewPosition = None
	review.mode = "object"
	return True


def _setReviewPosition(pos, clearNavigatorObject=True):
	globalVars.reviewPosition = pos
	return True


api.setNavigatorObject = _setNavigatorObject
api.setReviewPosition = _setReviewPosition
log = _Log()
recogUi = _RecogUi()


def _initTranslation():
	# Like NVDA: _ appears in the calling module.
	sys._getframe(1).f_globals["_"] = lambda text: text


_STUBS = {
	"addonHandler": _module("addonHandler", initTranslation=_initTranslation),
	"config": _module("config", conf={"paddleOcr": {}}),
	"languageHandler": _module("languageHandler", getLanguage=lambda: nvdaLanguage),
	"queueHandler": _module(
		"queueHandler",
		eventQueue=object(),
		queueFunction=lambda queue, func, *args: func(*args),
	),
	"ui": _module("ui", message=_say),
	"logHandler": _module("logHandler", log=log),
	"api": api,
	"globalVars": globalVars,
	"review": review,
	"winUser": _module("winUser", getCursorPos=lambda: list(_cursor), setCursorPos=_setCursorPos),
	"mouseHandler": _module(
		"mouseHandler",
		doPrimaryClick=lambda: mouse.append(("click", *_cursor)),
		doSecondaryClick=lambda: mouse.append(("right", *_cursor)),
	),
	"core": _module("core", callLater=lambda ms, func, *args: later.append((ms, func, args))),
	"locationHelper": _module("locationHelper", RectLTRB=_Rect),
	"contentRecog": _module(
		"contentRecog",
		ContentRecognizer=object,
		LinesWordsResult=_LinesWordsResult,
		LwrTextInfo=_LwrTextInfo,
		recogUi=_module("contentRecog.recogUi"),
	),
}


@pytest.fixture
def rec(monkeypatch):
	"""The recognizer module with NVDA stand-ins; a fresh state for every test."""
	for name, module in _STUBS.items():
		monkeypatch.setitem(sys.modules, name, module)
	ui = _STUBS["contentRecog"].recogUi
	ui.RecogResultNVDAObject = _ResultObject
	ui.recognizeNavigatorObject = recogUi.recognizeNavigatorObject
	monkeypatch.setitem(sys.modules, "contentRecog.recogUi", ui)
	pkg = _module(PKG, __path__=[str(PLUGIN)])
	monkeypatch.setitem(sys.modules, PKG, pkg)
	monkeypatch.setitem(sys.modules, f"{PKG}.engine", _FakeEngine)
	monkeypatch.delitem(sys.modules, f"{PKG}.recognizer", raising=False)
	# _importEngine appends lib/ to sys.path: keep it out of the test process.
	monkeypatch.setattr(sys, "path", list(sys.path))
	module = importlib.import_module(f"{PKG}.recognizer")
	# Tests do not depend on the runtime of this computer; test_missing_runtime_is_explained puts it back.
	module.realCheckRuntime = module._checkRuntime
	monkeypatch.setattr(module, "_checkRuntime", lambda: None)
	events.clear()
	log.warnings.clear()
	api.focus = None
	api.navigator = "button"
	globalVars.reviewPosition = "word in button"
	review.mode = "document"
	recogUi.__init__()
	_FakeEngine.gate.clear()
	_FakeEngine.built.clear()
	_STUBS["config"].conf["paddleOcr"] = {"language": "en", "allCyrillic": False, "autoRefresh": False}
	monkeypatch.setattr(sys.modules[__name__], "nvdaLanguage", "en")
	mouse.clear()
	later.clear()
	_cursor[:] = [500, 600]
	yield module
	# Let worker threads of the test finish.
	_FakeEngine.gate.set()


def _said():
	return [value for kind, value in events if kind == "say"]


def _results():
	return [value for kind, value in events if kind == "result"]


def _waitPending(ocr, value):
	end = time.monotonic() + WAIT
	while (ocr.pending() is None) != (value is None):
		assert time.monotonic() < end
		time.sleep(0.01)


def test_second_press_keeps_running(rec):
	ocr = rec.PaddleOcr()
	ocr.recognizeFromCommand()
	ocr.recognizeFromCommand()
	assert _said() == ["Recognizing", "Loading OCR models", "Recognition in progress"]
	_FakeEngine.gate.set()
	assert recogUi.done.wait(WAIT)
	assert [r.data for r in _results()] == [[LINE]]
	assert ocr.pending() is None


def test_press_after_result_starts_again(rec):
	ocr = rec.PaddleOcr()
	_FakeEngine.gate.set()
	ocr.recognizeFromCommand()
	assert recogUi.done.wait(WAIT)
	recogUi.done.clear()
	events.clear()
	ocr.recognizeFromCommand()
	assert recogUi.done.wait(WAIT)
	assert _said() == ["Recognizing"]
	assert len(_results()) == 1


def test_cancel_drops_result(rec):
	ocr = rec.PaddleOcr()
	ocr.recognizeFromCommand()
	ocr.cancel()
	assert ocr.pending() is None
	_FakeEngine.gate.set()
	time.sleep(0.2)
	assert _results() == []


def test_stuck_recognition_starts_over(rec, monkeypatch):
	monkeypatch.setattr(rec, "STUCK_AFTER", 0.2)
	ocr = rec.PaddleOcr()
	ocr.recognizeFromCommand()
	time.sleep(0.3)
	events.clear()
	ocr.recognizeFromCommand()
	said = _said()
	assert said[0] == "Recognizing"
	assert said[1].startswith("The previous recognition did not finish in 0.2 seconds")
	# The new request does not wait longer than STUCK_AFTER for the stuck one: NVDA gets an error.
	assert recogUi.done.wait(WAIT)
	assert isinstance(_results()[0], TimeoutError)
	# The stuck one finishes later; its result is dropped.
	_FakeEngine.gate.set()
	time.sleep(0.2)
	assert len(_results()) == 1


def test_stuck_notice_only_when_started(rec, monkeypatch):
	monkeypatch.setattr(rec, "STUCK_AFTER", 0.2)
	ocr = rec.PaddleOcr()
	ocr.recognizeFromCommand()
	time.sleep(0.3)
	events.clear()
	recogUi.visible = False
	ocr.recognizeFromCommand()
	assert _said() == ["Content is not visible"]
	# The notice is not left over for a later request.
	recogUi.visible = True
	ocr.recognizeFromCommand()
	said = _said()
	assert said[:2] == ["Content is not visible", "Recognizing"], said
	assert said[2].startswith("The previous recognition"), said


def test_auto_refresh_is_not_busy(rec):
	ocr = rec.PaddleOcr()
	_FakeEngine.gate.set()
	ocr.recognizeFromCommand()
	assert recogUi.done.wait(WAIT)
	# The result window asks for a refresh by itself; then the user closes it with Escape and presses
	# the command at once.
	_FakeEngine.gate.clear()
	refreshed = []
	ocr.recognize(_pixels(), _imageInfo(), refreshed.append)
	assert ocr.pending()[1] is False
	recogUi.done.clear()
	events.clear()
	ocr.recognizeFromCommand()
	assert _said() == ["Recognizing"]
	assert ocr.pending()[1] is True
	_FakeEngine.gate.set()
	assert recogUi.done.wait(WAIT)
	assert len(_results()) == 1
	assert refreshed == []


def test_in_result_window_nvda_answers(rec):
	ocr = rec.PaddleOcr()
	_FakeEngine.gate.set()
	ocr.recognizeFromCommand()
	assert recogUi.done.wait(WAIT)
	_FakeEngine.gate.clear()
	ocr.recognize(_pixels(), _imageInfo(), lambda result: None)
	api.focus = _ResultObject()
	events.clear()
	ocr.recognizeFromCommand()
	assert _said() == ["Already in a content recognition result"]


def test_missing_runtime_is_explained(rec, monkeypatch):
	def noDll(name):
		raise OSError(name)

	monkeypatch.delitem(sys.modules, "onnxruntime", raising=False)
	monkeypatch.setattr(ctypes, "WinDLL", noDll)
	monkeypatch.setattr(rec, "_checkRuntime", rec.realCheckRuntime)
	ocr = rec.PaddleOcr()
	ocr.recognizeFromCommand()
	assert recogUi.done.wait(WAIT)
	time.sleep(0.05)
	result = _results()[0]
	assert isinstance(result, rec.MissingRuntimeError)
	assert "MSVCP140_1.dll" in str(result)
	# The advice comes after the result, that is after NVDA's "Recognition failed".
	assert events[-1] == ("say", result.spoken)
	assert "Visual C++" in result.spoken


def _recognizeOnce(ocr):
	recogUi.done.clear()
	ocr.recognizeFromCommand()
	assert recogUi.done.wait(WAIT)


@pytest.mark.parametrize(
	("nvda", "allCyrillic", "charset"),
	[
		("ru", False, "eastSlavicOnly"),
		("en", False, "eastSlavicOnly"),
		("en", True, "anyCyrillic"),
		("ru", True, "anyCyrillic"),
		("mk", False, "anyCyrillic"),
		("sr", False, "anyCyrillic"),
	],
)
def test_cyrillic_charset(rec, monkeypatch, nvda, allCyrillic, charset):
	monkeypatch.setattr(sys.modules[__name__], "nvdaLanguage", nvda)
	conf = _STUBS["config"].conf["paddleOcr"]
	conf["language"] = "ru"
	conf["allCyrillic"] = allCyrillic
	_FakeEngine.gate.set()
	_recognizeOnce(rec.PaddleOcr())
	assert _FakeEngine.built == [charset]


def test_all_cyrillic_setting_rebuilds_only_cyrillic(rec):
	conf = _STUBS["config"].conf["paddleOcr"]
	ocr = rec.PaddleOcr()
	_FakeEngine.gate.set()
	_recognizeOnce(ocr)
	# In the Latin mode the setting changes nothing: the engine is kept, no "Loading OCR models".
	conf["allCyrillic"] = True
	events.clear()
	_recognizeOnce(ocr)
	assert _said() == ["Recognizing"]
	conf["language"] = "ru"
	_recognizeOnce(ocr)
	conf["allCyrillic"] = False
	_recognizeOnce(ocr)
	assert _FakeEngine.built == ["latinOnly", "anyCyrillic", "eastSlavicOnly"]


def test_library_outside_addon_is_logged(rec, monkeypatch):
	lib = str(PLUGIN / "lib")
	monkeypatch.setitem(sys.modules, "numpy", _module("numpy", __file__=f"{lib}/numpy/__init__.py"))
	monkeypatch.setitem(
		sys.modules, "onnxruntime", _module("onnxruntime", __file__="C:/other/onnxruntime/__init__.py")
	)
	rec._logLibraries(lib)
	assert len(log.warnings) == 1
	assert "onnxruntime" in log.warnings[0]


def _textInfo(rec, offset, foreground=True, edges=None):
	"""A result of one line "word next": the middles of the words are (110, 205) and (150, 205)."""
	word = {"x": 100, "y": 200, "width": 20, "height": 10, "text": "word"}
	if edges is not None:
		word["charEdges"] = edges
	nextWord = {"x": 140, "y": 200, "width": 20, "height": 10, "text": "next"}
	result = rec.PaddleResult([[word, nextWord]], _imageInfo())
	obj = types.SimpleNamespace(isInForeground=foreground)
	return result.makeTextInfo(obj, offset)


def _runLater(rec, monkeypatch, seconds):
	"""Runs the callLater calls pending now as if that much time had passed; new ones stay pending."""
	now = rec.time.monotonic() + seconds
	monkeypatch.setattr(rec.time, "monotonic", lambda: now)
	pending = list(later)
	later.clear()
	for _ms, func, args in pending:
		func(*args)


def test_click_in_word_middle_then_mouse_returns(rec, monkeypatch):
	_textInfo(rec, 0).activate()
	assert mouse == [("move", 110, 205), ("click", 110, 205)]
	_runLater(rec, monkeypatch, 1)
	assert _cursor == [500, 600]


def test_mouse_not_returned_if_user_moved_it(rec, monkeypatch):
	_textInfo(rec, 0).activate()
	_setCursorPos(300, 400)
	_runLater(rec, monkeypatch, 1)
	assert _cursor == [300, 400]
	assert rec._mouseHome is rec._mouseTarget is None


def test_shutdown_clears_engine_and_mouse(rec, monkeypatch):
	eng, key = object(), ("en", "latinOnly")
	rec._engine, rec._engineKey = eng, key
	_textInfo(rec, 0).activate()
	with rec._runLock:
		done = threading.Event()

		def shutdown():
			rec.shutdown()
			done.set()

		worker = threading.Thread(target=shutdown, daemon=True)
		worker.start()
		assert done.wait(WAIT)
		assert rec.isBusy()
		assert rec._engine is eng and rec._engineKey == key
		assert rec._mouseHome is rec._mouseTarget is None
	_runLater(rec, monkeypatch, 1)
	assert _cursor == [110, 205]

	_textInfo(rec, 5).activate()
	rec.shutdown()
	assert rec._engine is rec._engineKey is None
	assert rec._mouseHome is rec._mouseTarget is None
	assert not rec.isBusy()
	_runLater(rec, monkeypatch, 1)
	assert _cursor == [150, 205]


def test_mouse_waits_before_returning(rec, monkeypatch):
	_textInfo(rec, 0).activate()
	_runLater(rec, monkeypatch, 0.1)
	# Too early: the return is put off, the mouse stays on the word.
	assert _cursor == [110, 205]
	assert later


def test_quick_second_click_returns_to_user_place(rec, monkeypatch):
	_textInfo(rec, 0).activate()
	_textInfo(rec, 5).activate()
	assert mouse[-1] == ("click", 150, 205)
	_runLater(rec, monkeypatch, 1)
	assert _cursor == [500, 600]


@pytest.mark.parametrize("foreground", [False, True])
def test_no_click_when_impossible(rec, foreground):
	info = _textInfo(rec, 0, foreground)
	if foreground:
		info.result.words = []
	with pytest.raises(NotImplementedError):
		info.activate()
	assert mouse == []


def _navigators():
	return [value for kind, value in events if kind == "navigator"]


def test_navigator_object_by_default(rec):
	rec.PaddleOcr().recognizeFromCommand()
	assert _navigators() == ["button"]


def test_window_then_navigator_and_review_restored(rec):
	rec.PaddleOcr().recognizeFromCommand("window")
	assert _navigators() == ["window"]
	assert api.navigator == "button"
	assert globalVars.reviewPosition == "word in button"
	assert review.mode == "document"


def test_navigator_restored_when_capture_fails(rec, monkeypatch):
	def fail(recognizer):
		raise RuntimeError("capture failed")

	monkeypatch.setattr(_STUBS["contentRecog"].recogUi, "recognizeNavigatorObject", fail)
	with pytest.raises(RuntimeError):
		rec.PaddleOcr().recognizeFromCommand("desktop")
	assert api.navigator == "button"
	assert globalVars.reviewPosition == "word in button"


@pytest.mark.parametrize(
	("kind", "clicks"),
	[("single", ["click"]), ("double", ["click", "click"]), ("right", ["right"])],
)
def test_click_kinds(rec, monkeypatch, kind, clicks):
	_textInfo(rec, 5).click(kind)
	assert [m for m in mouse if m[0] != "move"] == [(c, 150, 205) for c in clicks]
	_runLater(rec, monkeypatch, 1)
	assert _cursor == [500, 600]


def _failThreadStart(self):
	raise RuntimeError("could not start thread")


def test_recognizeImage_releases_lock_if_thread_start_fails(rec, monkeypatch):
	with monkeypatch.context() as patch:
		patch.setattr(threading.Thread, "start", _failThreadStart)
		with pytest.raises(RuntimeError, match="could not start thread"):
			rec.recognizeImage(b"rgb", None, 1, 1, lambda result: None)
	assert not rec.isBusy()
	_FakeEngine.gate.set()
	done = threading.Event()
	assert rec.recognizeImage(b"rgb", None, 1, 1, lambda result: done.set())
	assert done.wait(WAIT)
	assert not rec.isBusy()


def test_recognize_clears_pending_if_thread_start_fails(rec, monkeypatch):
	ocr = rec.PaddleOcr()
	with monkeypatch.context() as patch:
		patch.setattr(threading.Thread, "start", _failThreadStart)
		with pytest.raises(RuntimeError, match="could not start thread"):
			ocr.recognize(_pixels(), _imageInfo(), recogUi.onFirstResult)
	assert ocr.pending() is None
	_FakeEngine.gate.set()
	ocr.recognize(_pixels(), _imageInfo(), recogUi.onFirstResult)
	assert recogUi.done.wait(WAIT)
	assert [r.data for r in _results()] == [[LINE]]


def test_clipboard_image(rec):
	done = threading.Event()
	got = []

	def onDone(result):
		got.append(result)
		done.set()

	assert not rec.isBusy()
	assert rec.recognizeImage(b"rgb", None, 1, 1, onDone)
	assert rec.isBusy()
	# A second picture while the first one is recognized does not start.
	assert not rec.recognizeImage(b"rgb", None, 1, 1, onDone)
	_FakeEngine.gate.set()
	assert done.wait(WAIT)
	assert got == [[LINE]]
	assert "Loading OCR models" in _said()
	# The lock is free again: the next picture starts.
	done.clear()
	assert rec.recognizeImage(b"rgb", None, 1, 1, onDone)
	assert done.wait(WAIT)


@pytest.mark.parametrize(
	("location", "visible"),
	[
		((385, -201, 127, 22), False),  # above the screen: the case from the NVDA log
		((2000, 100, 50, 20), False),  # right of the screen
		((385, -10, 127, 22), True),  # partly on the screen
		((100, 100, 200, 50), True),
	],
)
def test_off_screen_object(rec, monkeypatch, location, visible):
	desktop = types.SimpleNamespace(location=(0, 0, 1920, 1080))
	monkeypatch.setattr(api, "getDesktopObject", lambda: desktop, raising=False)
	assert rec.PaddleOcr().validateCaptureBounds(location) is visible
	assert bool(_said()) is not visible


def test_empty_result_has_no_rect(rec):
	info = _textInfo(rec, 0)
	assert info._getBoundingRectFromOffset(0) == _Rect(100, 200, 120, 210)
	info.result.words = []
	# The NVDA highlighter expects LookupError; NVDA's own version fails with AttributeError.
	with pytest.raises(LookupError):
		info._getBoundingRectFromOffset(0)


def test_cursor_position_is_the_character(rec, monkeypatch):
	edges = [100, 104, 109, 114, 120]
	info = _textInfo(rec, 1, edges=edges)
	# NVDA+NumpadDivide puts the mouse on the middle of the "o" of "word"...
	assert info._getBoundingRectFromOffset(1) == _Rect(104, 200, 109, 210)
	assert vars(info._get_pointAtStart()) == {"x": 106, "y": 205}
	assert info._getPointFromOffset(3).x == 117
	# ...but Enter still clicks the middle of the word.
	info.activate()
	assert mouse[-1] == ("click", 110, 205)
	# The space after the word and a word without character positions: the whole word, as in NVDA.
	assert info._getBoundingRectFromOffset(4) == _Rect(100, 200, 120, 210)
	assert info._getBoundingRectFromOffset(6) == _Rect(140, 200, 160, 210)


def test_character_positions_must_match_text(rec):
	# A text fix changed the length of the word: its character positions are not used.
	info = _textInfo(rec, 1, edges=[100, 110, 120])
	assert info._getBoundingRectFromOffset(1) == _Rect(100, 200, 120, 210)
