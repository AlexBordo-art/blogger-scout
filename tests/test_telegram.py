"""Тесты коллектора Telegram: разбор чисел, классификация статусов, разбор фикстур.

Все тесты офлайн — никакой сети. Живые страницы каналов (durov, varlamov,
meduzalive) и симулированная страница-заглушка без веб-превью лежат
в fixtures/telegram/*.json и подключаются через settings.use_fixtures=True.
"""

from __future__ import annotations

from datetime import timezone

import pytest
from selectolax.parser import HTMLParser

from blogger_scout.config import Settings
from blogger_scout.models import FetchStatus, Platform, Post
from blogger_scout.sources.base import NotSupportedError
from blogger_scout.sources.telegram import (
    TelegramCollector,
    _classify_html,
    _map_error_status,
    _parse_human_count,
    _parse_post,
    _parse_profile,
)
from blogger_scout.models import ProfileRef

FIXTURE_SETTINGS = Settings(use_fixtures=True)


# --- Разбор чисел в человеческом формате -----------------------------------

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("12 345 subscribers", 12345),
        ("12 345 subscribers", 12345),  # неразрывный пробел (nbsp)
        ("12 345", 12345),  # узкий неразрывный пробел (narrow nbsp)
        ("1.2K subscribers", 1200),
        ("5.6M subscribers", 5_600_000),
        ("239K subscribers", 239_000),
        ("11.4M", 11_400_000),
        ("3.62K", 3620),
        ("0", 0),
        ("1", 1),
        ("12 345 подписчиков", 12345),
        ("1.2K подписчиков", 1200),
        ("1,2K", 1200),  # запятая как десятичный разделитель
        ("", None),
        (None, None),
        ("   ", None),
        ("нет данных", None),
        ("subscribers", None),
    ],
)
def test_parse_human_count(raw: str | None, expected: int | None) -> None:
    assert _parse_human_count(raw) == expected


# --- Классификация статусов по HTML/HTTP-коду -------------------------------

def test_map_error_status_redirect_is_not_found() -> None:
    assert _map_error_status(302) is FetchStatus.NOT_FOUND
    assert _map_error_status(301) is FetchStatus.NOT_FOUND
    assert _map_error_status(404) is FetchStatus.NOT_FOUND


def test_map_error_status_rate_limited() -> None:
    assert _map_error_status(429) is FetchStatus.RATE_LIMITED


def test_map_error_status_other_is_error() -> None:
    assert _map_error_status(500) is FetchStatus.ERROR


def test_map_error_status_ok_means_needs_html_check() -> None:
    assert _map_error_status(200) is None


def test_classify_html_with_posts_is_ok() -> None:
    html = """
    <div class="tgme_widget_message" data-post="chan/1">
      <div class="tgme_widget_message_text">привет</div>
    </div>
    """
    assert _classify_html(html) is FetchStatus.OK


def test_classify_html_without_posts_is_blocked() -> None:
    html = """
    <div class="tgme_page_additional">
      Please open this link in your Telegram app to view content.
    </div>
    """
    assert _classify_html(html) is FetchStatus.BLOCKED


# --- Разбор одиночного поста: устойчивость к отсутствующим полям -----------

def _message_node(html: str):
    tree = HTMLParser(f'<div class="tgme_widget_message" data-post="chan/1">{html}</div>')
    return tree.css_first(".tgme_widget_message")


def test_parse_post_without_views() -> None:
    node = _message_node(
        '<div class="tgme_widget_message_text">просто текст без просмотров</div>'
        '<a class="tgme_widget_message_date" href="https://t.me/chan/1">'
        '<time datetime="2026-01-01T12:00:00+00:00"></time></a>'
    )
    post = _parse_post(node)
    assert post is not None
    assert post.views is None
    assert post.caption == "просто текст без просмотров"
    assert post.published_at is not None
    assert post.published_at.tzinfo is not None


def test_parse_post_without_text() -> None:
    node = _message_node(
        '<a class="tgme_widget_message_date" href="https://t.me/chan/2">'
        '<time datetime="2026-01-02T08:30:00+00:00"></time></a>'
        '<span class="tgme_widget_message_views">1.2K</span>'
    )
    post = _parse_post(node)
    assert post is not None
    assert post.caption is None
    assert post.views == 1200


def test_parse_post_without_url_returns_none() -> None:
    # Ни ссылки в .tgme_widget_message_date, ни атрибута data-post — восстановить
    # ссылку на пост не из чего, такой пост надёжно не идентифицировать.
    tree = HTMLParser('<div class="tgme_widget_message"><div class="tgme_widget_message_text">без ссылки на пост</div></div>')
    node = tree.css_first(".tgme_widget_message")
    assert _parse_post(node) is None


def test_parse_post_likes_and_comments_always_none() -> None:
    node = _message_node(
        '<a class="tgme_widget_message_date" href="https://t.me/chan/3">'
        '<time datetime="2026-01-03T00:00:00+00:00"></time></a>'
    )
    post = _parse_post(node)
    assert post is not None
    assert post.likes is None
    assert post.comments is None
    assert post.is_short is None


def test_parse_post_video_detection() -> None:
    node = _message_node(
        '<a class="tgme_widget_message_date" href="https://t.me/chan/4">'
        '<time datetime="2026-01-04T00:00:00+00:00"></time></a>'
        '<i class="tgme_widget_message_video_thumb" style="background-image:url(\'https://cdn/thumb.jpg\')"></i>'
        '<video class="tgme_widget_message_video js-message_video" src="https://cdn/video.mp4"></video>'
        '<time class="message_video_duration">1:05</time>'
    )
    post = _parse_post(node)
    assert post is not None
    assert post.is_video is True
    assert post.video_url == "https://cdn/video.mp4"
    assert post.thumbnail_url == "https://cdn/thumb.jpg"
    assert post.duration_sec == 65.0


def test_parse_post_photo_thumbnail() -> None:
    node = _message_node(
        '<a class="tgme_widget_message_date" href="https://t.me/chan/5">'
        '<time datetime="2026-01-05T00:00:00+00:00"></time></a>'
        '<a class="tgme_widget_message_photo_wrap" style="background-image:url(\'https://cdn/photo.jpg\')">'
        '<div class="tgme_widget_message_photo"></div></a>'
    )
    post = _parse_post(node)
    assert post is not None
    assert post.is_video is False
    assert post.thumbnail_url == "https://cdn/photo.jpg"
    assert post.video_url is None


# --- Разбор фикстур целых страниц в Profile (без сети) ----------------------

REF = ProfileRef(platform=Platform.TELEGRAM, handle="durov", url="https://t.me/durov")


def _load_fixture_html(handle: str) -> str:
    import json
    from pathlib import Path

    from blogger_scout.cache import FIXTURES_DIR

    path = FIXTURES_DIR / "telegram" / f"{handle}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["html"]


def test_parse_profile_durov_fixture() -> None:
    html = _load_fixture_html("durov")
    profile = _parse_profile(REF, FetchStatus.OK, html)

    assert profile.status is FetchStatus.OK
    assert profile.display_name == "Pavel Durov"
    assert profile.followers is not None and profile.followers > 1_000_000
    assert profile.bio
    assert profile.avatar_url and profile.avatar_url.startswith("http")
    assert profile.posts_count is None
    assert len(profile.posts) > 0

    for post in profile.posts:
        assert isinstance(post, Post)
        assert post.likes is None
        assert post.comments is None
        assert post.is_short is None
        if post.published_at is not None:
            assert post.published_at.tzinfo is not None


def test_parse_profile_varlamov_fixture_smaller_channel() -> None:
    html = _load_fixture_html("varlamov")
    ref = ProfileRef(platform=Platform.TELEGRAM, handle="varlamov", url="https://t.me/varlamov")
    profile = _parse_profile(ref, FetchStatus.OK, html)

    assert profile.display_name
    assert profile.followers is not None
    assert 0 < profile.followers < 10_000_000
    assert len(profile.posts) > 0
    views = [p.views for p in profile.posts if p.views is not None]
    assert views  # хотя бы у части постов просмотры распознались


def test_parse_profile_blocked_fixture_has_no_posts() -> None:
    html = _load_fixture_html("preview_disabled_sim")
    ref = ProfileRef(
        platform=Platform.TELEGRAM, handle="preview_disabled_sim", url="https://t.me/preview_disabled_sim"
    )
    status = _classify_html(html)
    assert status is FetchStatus.BLOCKED

    profile = _parse_profile(ref, status, html)
    assert profile.status is FetchStatus.BLOCKED
    assert profile.posts == []


# --- Сквозной путь через TelegramCollector в режиме фикстур (без сети) -----

def test_collector_fetch_uses_fixtures_without_network() -> None:
    collector = TelegramCollector(settings=FIXTURE_SETTINGS)
    profile = collector.fetch("meduzalive")
    assert profile.status is FetchStatus.OK
    assert profile.ref.handle == "meduzalive"
    assert profile.followers is not None
    assert len(profile.posts) > 0


def test_collector_exists_ok_via_fixture() -> None:
    collector = TelegramCollector(settings=FIXTURE_SETTINGS)
    assert collector.exists("durov") == (True, FetchStatus.OK)


def test_collector_exists_blocked_via_fixture() -> None:
    collector = TelegramCollector(settings=FIXTURE_SETTINGS)
    assert collector.exists("preview_disabled_sim") == (True, FetchStatus.BLOCKED)


def test_collector_fetch_missing_fixture_raises() -> None:
    from blogger_scout.cache import FixtureNotFoundError

    collector = TelegramCollector(settings=FIXTURE_SETTINGS)
    with pytest.raises(FixtureNotFoundError):
        collector.fetch("no_such_fixture_channel")


# --- search()/similar() — честный отказ, а не выдуманный эндпоинт ----------

def test_search_raises_not_supported() -> None:
    collector = TelegramCollector(settings=FIXTURE_SETTINGS)
    with pytest.raises(NotSupportedError):
        collector.search("путешествия")


def test_similar_raises_not_supported() -> None:
    collector = TelegramCollector(settings=FIXTURE_SETTINGS)
    with pytest.raises(NotSupportedError):
        collector.similar(REF)
