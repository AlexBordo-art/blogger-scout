"""Базовые тесты сериализации моделей данных."""

from __future__ import annotations

from datetime import datetime, timezone

from blogger_scout.models import (
    Candidate,
    CandidateSource,
    FetchStatus,
    Metrics,
    Platform,
    Post,
    Profile,
    ProfileRef,
)


def test_profile_ref_roundtrip() -> None:
    ref = ProfileRef(platform=Platform.INSTAGRAM, handle="@Nickname/", url="https://instagram.com/nickname")
    # Валидатор должен нормализовать handle: без '@', без слэшей, в нижнем регистре.
    assert ref.handle == "nickname"

    dumped = ref.model_dump()
    restored = ProfileRef.model_validate(dumped)
    assert restored == ref

    as_json = ref.model_dump_json()
    restored_from_json = ProfileRef.model_validate_json(as_json)
    assert restored_from_json == ref


def test_post_roundtrip() -> None:
    post = Post(
        id="123",
        url="https://instagram.com/p/abc/",
        caption="тестовая подпись",
        likes=10,
        comments=2,
        views=None,
        published_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        is_video=True,
        duration_sec=15.5,
        is_short=True,
        thumbnail_url=None,
        video_url=None,
    )
    dumped = post.model_dump()
    restored = Post.model_validate(dumped)
    assert restored == post


def test_profile_defaults() -> None:
    ref = ProfileRef(platform=Platform.YOUTUBE, handle="channel", url="https://youtube.com/@channel")
    profile = Profile(
        ref=ref,
        status=FetchStatus.OK,
        display_name="Test Channel",
        bio=None,
        followers=1000,
        following=None,
        posts_count=None,
        is_verified=None,
        is_business=None,
        external_url=None,
        avatar_url=None,
        numeric_id=None,
        fetched_at=datetime.now(timezone.utc),
        error=None,
    )
    # posts и raw по умолчанию должны быть пустыми, а не общими для всех инстансов.
    assert profile.posts == []
    assert profile.raw == {}

    profile.posts.append(
        Post(
            id="1",
            url="https://example.com/1",
            caption=None,
            likes=None,
            comments=None,
            views=None,
            published_at=None,
            is_video=False,
            duration_sec=None,
            is_short=None,
            thumbnail_url=None,
            video_url=None,
        )
    )

    other_ref = ProfileRef(platform=Platform.TELEGRAM, handle="other", url="https://t.me/other")
    other_profile = Profile(
        ref=other_ref,
        status=FetchStatus.NOT_FOUND,
        display_name=None,
        bio=None,
        followers=None,
        following=None,
        posts_count=None,
        is_verified=None,
        is_business=None,
        external_url=None,
        avatar_url=None,
        numeric_id=None,
        fetched_at=datetime.now(timezone.utc),
        error="не найден",
    )
    # Мутация posts у одного профиля не должна затрагивать другой (нет расшаренного дефолта).
    assert other_profile.posts == []


def test_metrics_and_candidate() -> None:
    metrics = Metrics(
        er=4.2,
        avg_likes=100.0,
        avg_comments=5.0,
        avg_views=None,
        posts_per_week=3.5,
        shorts_ratio=0.6,
        avg_duration_sec=22.0,
        sample_size=12,
    )
    ref = ProfileRef(platform=Platform.INSTAGRAM, handle="candidate", url="https://instagram.com/candidate")
    candidate = Candidate(
        ref=ref,
        source=CandidateSource.IG_CHAINING,
        profile=None,
        metrics=metrics,
        score=0.87,
        reasoning="похож по тематике и охватам",
        rejected_reason=None,
    )
    assert candidate.verified is False

    dumped = candidate.model_dump()
    restored = Candidate.model_validate(dumped)
    assert restored == candidate


def test_enums_are_str() -> None:
    assert Platform.INSTAGRAM == "instagram"
    assert FetchStatus.PLATFORM_ERROR == "platform_error"
    assert CandidateSource.SEED == "seed"
