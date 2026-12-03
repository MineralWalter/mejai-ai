import unittest

from src.research.utils import determine_lane


class RegionRoutingTests(unittest.TestCase):
    def test_collection_regions_match_research_regions(self):
        examples = {
            "VN2_123": "sea",
            "SG2_123": "sea",
            "TW2_123": "sea",
            "OC1_123": "sea",
            "PH2_123": "sea",
            "TH2_123": "sea",
            "KR_123": "asia",
            "JP1_123": "asia",
            "EUW1_123": "europe",
            "EUN1_123": "europe",
            "TR1_123": "europe",
            "RU_123": "europe",
            "NA1_123": "americas",
            "BR1_123": "americas",
            "LA1_123": "americas",
            "LA2_123": "americas",
        }

        for match_id, expected_region in examples.items():
            with self.subTest(match_id=match_id):
                self.assertEqual(determine_lane(match_id), expected_region)

    def test_match_id_prefix_matching_is_case_insensitive(self):
        self.assertEqual(determine_lane("tw2_123"), "sea")
        self.assertEqual(determine_lane("oc1_123"), "sea")

    def test_unknown_region_returns_none(self):
        self.assertIsNone(determine_lane("UNKNOWN_123"))


if __name__ == "__main__":
    unittest.main()
