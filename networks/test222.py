from typing import List


class Solution:
    def removeDuplicates(self, nums: List[int]) -> int:
        i, j, k = 0, 1, 0  # i用来保留保存数组的起始地址，jk负责移动
        while (j < len(nums)):
            if (nums[i] != nums[j]):
                nums[k] = nums[j]
                k += 1
                i += 1
                j += 1
            else:
                while (nums[i] == nums[j]):
                    if (j - i <= 2):
                        nums[k] = nums[i]
                        k += 1
                        j += 1

                i = j
                j = i+1
def main():
    nums=[1,1,1,2,2]
    solution=Solution()
    solution.removeDuplicates(nums)
if __name__ =="__main__":
    main()



