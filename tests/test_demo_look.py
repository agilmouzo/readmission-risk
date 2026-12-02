from readmission import demo_look


def test_bar_places_the_three_marks_on_a_0_to_50_percent_scale():
    html = demo_look.risk_bar_html("en", probability=0.25, baseline=0.112, threshold=0.1971)
    assert 'class="rdot" style="left:50.0%"' in html  # 25% of 50%
    assert 'class="rtick" style="left:22.4%"' in html  # the average, 11.2% of 50%
    assert 'class="rtick" style="left:39.42%"' in html  # the threshold
    assert "Average 11.2%" in html and "High-risk threshold 19.7%" in html


def test_bar_switches_to_a_0_to_100_percent_scale_for_very_high_risks():
    html = demo_look.risk_bar_html("en", probability=0.8, baseline=0.112, threshold=0.1971)
    assert 'class="rdot" style="left:80.0%"' in html
    assert 'class="rtick" style="left:11.2%"' in html


def test_bar_speaks_spanish_with_decimal_commas_and_describes_itself():
    html = demo_look.risk_bar_html("es", probability=0.152, baseline=0.112, threshold=0.1971)
    assert "Media 11,2%" in html and "Umbral de alto riesgo 19,7%" in html
    assert 'role="img"' in html and "aria-label=" in html
